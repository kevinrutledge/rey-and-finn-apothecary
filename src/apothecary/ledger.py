"""Immutable SQLite WAL ledger for GAAP perpetual inventory accounting in D&D integer copper minor units."""

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "CAPACITY_COST_GOLD",
    "CHANNELS",
    "COPPER_PER_GOLD",
    "INITIAL_GOLD",
    "INITIAL_ML_CAPACITY",
    "INITIAL_POTION_CAPACITY",
    "MAX_ACTIVE_SKUS",
    "MAX_POTION_PRICE",
    "MIN_POTION_PRICE",
    "ML_CAPACITY_STEP",
    "MS_PER_TICK",
    "POTION_CAPACITY_STEP",
    "POTION_ML",
    "ApothecaryLedger",
    "BalanceSheet",
    "CashFlowStatement",
    "CheckoutResult",
    "GuardedPriceUpdateResult",
    "IdempotencyConflictError",
    "IncomeStatement",
    "InsufficientFundsError",
    "InsufficientInventoryError",
    "InvariantReport",
    "JournalEntrySummary",
    "LedgerCapacityError",
    "LedgerError",
    "LedgerSnapshot",
    "OrderLineItem",
    "OrderSearchPage",
    "PotionMix",
    "PotionRecipe",
    "TrialBalanceRow",
    "WriteResult",
    "allocate_mwac",
    "canonical_request_hash",
]

Channel = Literal["red", "green", "blue", "dark"]
SortColumn = Literal["customer_name", "item_sku", "line_item_total", "timestamp"]
SortOrder = Literal["asc", "desc"]

# Four primary alchemical fluid channels matching the 100 ml potion specification.
CHANNELS: tuple[Channel, ...] = ("red", "green", "blue", "dark")

# Official D&D 5e minor-unit currency ratio (1 gold piece = 100 copper pieces) for exact MWAC costing.
COPPER_PER_GOLD = 100

# Virtual clock cadence: 1 simulation tick = 2 virtual hours = 7,200,000 ms.
MS_PER_TICK = 7_200_000

# Starting capital and storage limits defined by the shop economy rules.
INITIAL_GOLD = 100
INITIAL_POTION_CAPACITY = 50
INITIAL_ML_CAPACITY = 10_000

# Daily capacity upgrade increments and fixed gold cost per unit.
POTION_CAPACITY_STEP = 50
ML_CAPACITY_STEP = 10_000
CAPACITY_COST_GOLD = 1_000

# Catalog bounds: each bottle consumes 100 ml and at most 6 SKUs may be active at once.
POTION_ML = 100
MAX_ACTIVE_SKUS = 6
MIN_POTION_PRICE = 1
MAX_POTION_PRICE = 500

# SKU identifier constraint matching external catalog specs.
SKU_PATTERN = re.compile(r"^[A-Za-z0-9_]{1,20}$")

# SQLite busy timeout and bounded jittered retry parameters for transient lock contention.
SQLITE_BUSY_TIMEOUT_MS = 5_000
SQLITE_RETRY_MAX_ATTEMPTS = 6
SQLITE_RETRY_BASE_MS = 4.0
SQLITE_RETRY_CAP_MS = 80.0
SQLITE_TRANSIENT_BUSY_CODES = frozenset({5, 6, 261, 517})
SQLITE_WAL_AUTOCHECKPOINT_PAGES = 1_000
SQLITE_JOURNAL_SIZE_LIMIT_BYTES = 67_108_864

# GAAP perpetual-inventory chart of accounts (debits +, credits -).
CHART_OF_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("shop_cash", "asset"),
    ("raw_liquid_inventory", "asset"),
    ("finished_goods_inventory", "asset"),
    ("storage_equipment", "asset"),
    ("owner_equity", "equity"),
    ("sales_revenue", "revenue"),
    ("cogs", "expense"),
)

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")

ORDER_SORT_SQL: dict[SortColumn, str] = {
    "customer_name": "customer_name",
    "item_sku": "sku",
    "line_item_total": "line_item_total",
    "timestamp": "id",
}

RESET_DROP_TABLES: tuple[str, ...] = (
    "medallion_watermarks",
    "gold_class_telemetry",
    "gold_sku_velocity",
    "gold_daily_pnl",
    "silver_quarantine",
    "silver_ledger_events",
    "silver_visit_features",
    "catalog_write_audit",
    "order_line_items",
    "cart_items",
    "carts",
    "demand_events",
    "visit_events",
    "potion_balances",
    "liquid_balances",
    "capacity_balances",
    "account_balances",
    "potion_ledger",
    "liquid_ledger",
    "capacity_ledger",
    "gold_postings",
    "journal_entries",
    "potion_recipes",
    "accounts",
)


class LedgerError(Exception):
    """Base exception for accounting and inventory constraint violations."""


class IdempotencyConflictError(LedgerError):
    """Raised when an existing idempotency key is reused with different parameters."""


class InsufficientFundsError(LedgerError):
    """Raised when a purchase exceeds available shop cash."""


class InsufficientInventoryError(LedgerError):
    """Raised when bottling or checkout exceeds available liquid or potion stock."""


class LedgerCapacityError(LedgerError):
    """Raised when a barrel delivery or brew would exceed storage capacity."""


def canonical_request_hash(entry_type: str, payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint of an operation and its parameters for idempotency checks."""
    encoded = json.dumps({"entry_type": entry_type, **payload}, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class GuardedPriceUpdateResult:
    replayed: bool
    sku: str
    old_price_gold: int
    new_price_gold: int
    idempotency_key: str
    reason: str


def allocate_mwac(avail_cost_copper: int, avail_qty: int, consume_qty: int) -> int:
    """Moving Weighted Average Cost allocation in integer copper with exact full-drain residual."""
    if consume_qty <= 0 or avail_qty <= 0 or avail_cost_copper <= 0:
        return 0
    if consume_qty >= avail_qty:
        return avail_cost_copper
    allocated = (avail_cost_copper * consume_qty + avail_qty // 2) // avail_qty
    return max(0, min(avail_cost_copper, allocated))


@dataclass(frozen=True)
class PotionMix:
    red: int
    green: int
    blue: int
    dark: int

    def __post_init__(self) -> None:
        parts = (self.red, self.green, self.blue, self.dark)
        if any(val < 0 for val in parts):
            raise ValueError(f"Potion channel volumes must be non-negative: {parts}")
        if sum(parts) != POTION_ML:
            raise ValueError(f"Potion channels must sum to exactly {POTION_ML} ml, got {sum(parts)}")

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.red, self.green, self.blue, self.dark)

    def as_dict(self) -> dict[Channel, int]:
        return {"red": self.red, "green": self.green, "blue": self.blue, "dark": self.dark}


@dataclass(frozen=True)
class PotionRecipe:
    sku: str
    name: str
    mix: PotionMix
    price_gold: int
    active: bool


@dataclass(frozen=True)
class LedgerSnapshot:
    gold: int
    liquid_ml: dict[Channel, int]
    potion_inventory: dict[str, int]
    potion_capacity: int
    ml_capacity: int
    total_ml: int
    total_potions: int
    cash_copper: int = 0
    raw_liquid_cost_copper: int = 0
    finished_goods_cost_copper: int = 0
    liquid_cost_copper: dict[Channel, int] = field(default_factory=dict)
    potion_cost_copper: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WriteResult:
    journal_entry_id: int
    replayed: bool


@dataclass(frozen=True)
class CheckoutResult:
    journal_entry_id: int
    replayed: bool
    total_potions_bought: int
    total_gold_paid: int
    total_cogs_copper: int = 0


@dataclass(frozen=True)
class OrderLineItem:
    line_item_id: int
    sku: str
    item_sku: str
    potion_name: str
    customer_name: str
    character_class: str
    quantity: int
    line_item_total: int
    tick: int
    timestamp: str
    cogs_copper: int = 0


@dataclass(frozen=True)
class OrderSearchPage:
    previous: str
    next: str
    total_count: int
    results: list[OrderLineItem]


@dataclass(frozen=True)
class JournalEntrySummary:
    id: int
    idempotency_key: str
    entry_type: str
    tick: int
    description: str
    cash_delta_gold: int
    created_at: str
    cash_delta_copper: int = 0
    virtual_ts_ms: int = 0


@dataclass(frozen=True)
class TrialBalanceRow:
    code: str
    account_type: str
    debit_copper: int
    credit_copper: int
    net_copper: int


@dataclass(frozen=True)
class IncomeStatement:
    revenue_copper: int
    cogs_copper: int
    gross_profit_copper: int
    opex_copper: int
    net_income_copper: int


@dataclass(frozen=True)
class BalanceSheet:
    cash_copper: int
    raw_liquid_inventory_copper: int
    finished_goods_inventory_copper: int
    storage_equipment_copper: int
    total_assets_copper: int
    total_liabilities_copper: int
    paid_in_capital_copper: int
    retained_earnings_copper: int
    total_equity_copper: int


@dataclass(frozen=True)
class CashFlowStatement:
    operating_cash_flow_direct_copper: int
    operating_cash_flow_indirect_copper: int
    investing_cash_flow_copper: int
    financing_cash_flow_copper: int
    net_cash_change_copper: int
    reconciled: bool


@dataclass(frozen=True)
class InvariantReport:
    ok: bool
    unbalanced_journal_entries: int
    negative_gold: bool
    negative_liquid_channels: list[str]
    negative_potion_skus: list[str]
    ml_over_capacity: bool
    potions_over_capacity: bool
    projection_drift: bool = False
    balance_sheet_balanced: bool = True
    subledger_gl_reconciled: bool = True
    cash_flow_reconciled: bool = True


def validate_sku(sku: str) -> str:
    if not SKU_PATTERN.match(sku):
        raise ValueError(f"Invalid SKU '{sku}': must match ^[A-Za-z0-9_]{{1,20}}$")
    return sku


def validate_price(price_gold: int) -> int:
    if not MIN_POTION_PRICE <= price_gold <= MAX_POTION_PRICE:
        raise ValueError(f"Potion price must lie in [{MIN_POTION_PRICE}, {MAX_POTION_PRICE}], got {price_gold}")
    return price_gold


class ApothecaryLedger:
    """Append-only GAAP double-entry SQLite WAL ledger with thread-local connection pooling."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        synchronous: Literal["FULL", "NORMAL"] = "FULL",
        reuse_connection: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.synchronous = synchronous
        self.reuse_connection = reuse_connection
        self.local = threading.local()
        self.pool_lock = threading.Lock()
        self.pool_epoch = 0
        self.open_conns: list[sqlite3.Connection] = []
        self.account_id_cache: dict[str, int] = {}
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def create_raw_connection(self, *, set_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        if set_wal:
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute(f"PRAGMA synchronous = {self.synchronous};")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS};")
        conn.execute(f"PRAGMA wal_autocheckpoint = {SQLITE_WAL_AUTOCHECKPOINT_PAGES};")
        conn.execute(f"PRAGMA journal_size_limit = {SQLITE_JOURNAL_SIZE_LIMIT_BYTES};")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -16000;")
        return conn

    def open_connection(self) -> sqlite3.Connection:
        if self.reuse_connection:
            cached: sqlite3.Connection | None = getattr(self.local, "conn", None)
            cached_epoch: int = getattr(self.local, "epoch", -1)
            if cached is not None and cached_epoch == self.pool_epoch:
                return cached
            conn = self.create_raw_connection(set_wal=False)
            with self.pool_lock:
                self.local.conn = conn
                self.local.epoch = self.pool_epoch
                self.open_conns.append(conn)
            return conn
        return self.create_raw_connection(set_wal=False)

    def close(self) -> None:
        with self.pool_lock:
            self.pool_epoch += 1
            conns = list(self.open_conns)
            self.open_conns.clear()
        for conn in conns:
            with suppress(sqlite3.Error):
                conn.close()
        if hasattr(self.local, "conn"):
            delattr(self.local, "conn")

    def _begin_with_jitter(self, conn: sqlite3.Connection, statement: str) -> None:
        for attempt in range(SQLITE_RETRY_MAX_ATTEMPTS):
            try:
                conn.execute(statement)
                return
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", None)
                is_busy = code in SQLITE_TRANSIENT_BUSY_CODES or "locked" in str(exc).lower() or "busy" in str(exc).lower()
                if not is_busy or attempt == SQLITE_RETRY_MAX_ATTEMPTS - 1:
                    raise
                upper_ms = min(SQLITE_RETRY_CAP_MS, SQLITE_RETRY_BASE_MS * (2**attempt))
                time.sleep(random.uniform(0.0, upper_ms) / 1000.0)

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a WAL MVCC connection wrapped in a BEGIN DEFERRED read snapshot."""
        conn = self.open_connection()
        started_tx = False
        try:
            if not conn.in_transaction:
                self._begin_with_jitter(conn, "BEGIN DEFERRED;")
                started_tx = True
            yield conn
            if started_tx and conn.in_transaction:
                conn.execute("COMMIT;")
        except BaseException:
            if started_tx and conn.in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK;")
            raise
        finally:
            if not self.reuse_connection:
                conn.close()

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self.open_connection()
        try:
            # BEGIN IMMEDIATE acquires the SQLite write lock before any read-then-write check.
            self._begin_with_jitter(conn, "BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK;")
            raise
        finally:
            if not self.reuse_connection:
                conn.close()

    def initialize(self) -> None:
        # Fast path: skip DDL if another worker already initialized the schema and seed entry.
        with self.read_conn() as conn:
            has_schema = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'capacity_balances'"
            ).fetchone()
            if has_schema is not None:
                seeded = conn.execute(
                    "SELECT 1 FROM journal_entries WHERE idempotency_key = 'seed:initial'"
                ).fetchone()
                if seeded is not None:
                    return

        init_conn = self.create_raw_connection(set_wal=True)
        try:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            init_conn.executescript(schema_sql)
        finally:
            init_conn.close()

        with self.write_tx() as conn:
            for code, account_type in CHART_OF_ACCOUNTS:
                conn.execute(
                    "INSERT OR IGNORE INTO accounts (code, account_type) VALUES (?, ?)",
                    (code, account_type),
                )

            existing = conn.execute(
                "SELECT id FROM journal_entries WHERE idempotency_key = 'seed:initial'"
            ).fetchone()
            if existing is None:
                entry_id = self.insert_journal_entry(
                    conn,
                    idempotency_key="seed:initial",
                    entry_type="SEED",
                    tick=0,
                    virtual_ts_ms=0,
                    description="Initial shop capital and storage allocation",
                )
                seed_copper = INITIAL_GOLD * COPPER_PER_GOLD
                self.post_balanced_copper(
                    conn,
                    journal_entry_id=entry_id,
                    legs=[("shop_cash", seed_copper), ("owner_equity", -seed_copper)],
                )
                conn.execute(
                    """
                    INSERT INTO capacity_ledger (journal_entry_id, potion_cap_delta, ml_cap_delta)
                    VALUES (?, ?, ?)
                    """,
                    (entry_id, INITIAL_POTION_CAPACITY, INITIAL_ML_CAPACITY),
                )

    def reset(self) -> None:
        """Drop and recreate operational tables so immutability triggers stay enforced."""
        conn = self.open_connection()
        conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            for table in RESET_DROP_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute("COMMIT;")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")
            if not self.reuse_connection:
                conn.close()
        self.account_id_cache.clear()
        self.initialize()
        with suppress(sqlite3.Error):
            self.wal_checkpoint(mode="TRUNCATE")

    def journal_mode(self) -> str:
        conn = self.open_connection()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row is not None else ""
        finally:
            if not self.reuse_connection:
                conn.close()

    def wal_checkpoint(
        self,
        *,
        mode: Literal["PASSIVE", "FULL", "RESTART", "TRUNCATE"] = "PASSIVE",
    ) -> tuple[int, int, int]:
        conn = self.open_connection()
        try:
            row = conn.execute(f"PRAGMA wal_checkpoint({mode});").fetchone()
            if row is None:
                return (0, 0, 0)
            return (int(row[0]), int(row[1]), int(row[2]))
        finally:
            if not self.reuse_connection:
                conn.close()

    def wal_checkpoint_passive(self) -> tuple[int, int, int]:
        return self.wal_checkpoint(mode="PASSIVE")

    def max_tick(self) -> int:
        with self.read_conn() as conn:
            row = conn.execute("SELECT COALESCE(MAX(tick), 0) AS m FROM journal_entries").fetchone()
            return int(row["m"]) if row is not None else 0

    def account_id(self, conn: sqlite3.Connection, code: str) -> int:
        cached = self.account_id_cache.get(code)
        if cached is not None:
            return cached
        row = conn.execute("SELECT id FROM accounts WHERE code = ?", (code,)).fetchone()
        if row is None:
            raise LedgerError(f"Unknown account code: {code}")
        acct_id = int(row["id"])
        self.account_id_cache[code] = acct_id
        return acct_id

    def check_idempotent_replay(
        self,
        conn: sqlite3.Connection,
        *,
        idempotency_key: str,
        entry_type: str,
        request_hash: str,
    ) -> int | None:
        existing = conn.execute(
            "SELECT id, entry_type, request_hash FROM journal_entries WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing is None:
            return None
        stored_type = str(existing["entry_type"])
        stored_hash = str(existing["request_hash"])
        if stored_type != entry_type or (stored_hash and stored_hash != request_hash):
            raise IdempotencyConflictError(
                f"Idempotency key '{idempotency_key}' was already used for a different {stored_type} payload"
            )
        return int(existing["id"])

    def insert_journal_entry(
        self,
        conn: sqlite3.Connection,
        *,
        idempotency_key: str,
        entry_type: str,
        tick: int,
        description: str,
        virtual_ts_ms: int | None = None,
        request_hash: str = "",
    ) -> int:
        ts_ms = tick * MS_PER_TICK if virtual_ts_ms is None else virtual_ts_ms
        cursor = conn.execute(
            """
            INSERT INTO journal_entries (idempotency_key, entry_type, request_hash, tick, virtual_ts_ms, description)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (idempotency_key, entry_type, request_hash, tick, ts_ms, description),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)

    def post_balanced_copper(
        self,
        conn: sqlite3.Connection,
        *,
        journal_entry_id: int,
        legs: list[tuple[str, int]],
    ) -> None:
        if sum(amount for _, amount in legs) != 0:
            raise LedgerError(f"Unbalanced double-entry copper postings: {legs}")
        for code, amount in legs:
            if amount == 0:
                continue
            conn.execute(
                """
                INSERT INTO gold_postings (journal_entry_id, account_id, amount_copper)
                VALUES (?, ?, ?)
                """,
                (journal_entry_id, self.account_id(conn, code), amount),
            )

    def read_snapshot_in_conn(self, conn: sqlite3.Connection) -> LedgerSnapshot:
        """O(1) snapshot from trigger-maintained balance projections."""
        acct_totals: dict[str, int] = {}
        for row in conn.execute(
            """
            SELECT a.code, COALESCE(ab.balance_copper, 0) AS bal
            FROM accounts a
            LEFT JOIN account_balances ab ON ab.account_id = a.id
            """
        ):
            acct_totals[str(row["code"])] = int(row["bal"])

        cash_copper = acct_totals.get("shop_cash", 0)
        raw_cost = acct_totals.get("raw_liquid_inventory", 0)
        fg_cost = acct_totals.get("finished_goods_inventory", 0)

        liquid_ml: dict[Channel, int] = dict.fromkeys(CHANNELS, 0)
        liquid_cost_copper: dict[Channel, int] = dict.fromkeys(CHANNELS, 0)
        for row in conn.execute("SELECT channel, total_ml, total_cost_copper FROM liquid_balances"):
            ch_val = str(row["channel"])
            for valid_ch in CHANNELS:
                if ch_val == valid_ch:
                    liquid_ml[valid_ch] = int(row["total_ml"])
                    liquid_cost_copper[valid_ch] = int(row["total_cost_copper"])
                    break

        potion_inventory: dict[str, int] = {}
        potion_cost_copper: dict[str, int] = {}
        for row in conn.execute(
            """
            SELECT r.sku, COALESCE(pb.total_qty, 0) AS qty, COALESCE(pb.total_cost_copper, 0) AS cost
            FROM potion_recipes r
            LEFT JOIN potion_balances pb ON pb.sku = r.sku
            ORDER BY r.sku
            """
        ):
            sku = str(row["sku"])
            potion_inventory[sku] = int(row["qty"])
            potion_cost_copper[sku] = int(row["cost"])

        cap_row = conn.execute(
            "SELECT potion_cap, ml_cap FROM capacity_balances WHERE singleton = 1"
        ).fetchone()
        potion_capacity = int(cap_row["potion_cap"]) if cap_row is not None else 0
        ml_capacity = int(cap_row["ml_cap"]) if cap_row is not None else 0

        return LedgerSnapshot(
            gold=cash_copper // COPPER_PER_GOLD,
            liquid_ml=liquid_ml,
            potion_inventory=potion_inventory,
            potion_capacity=potion_capacity,
            ml_capacity=ml_capacity,
            total_ml=sum(liquid_ml.values()),
            total_potions=sum(potion_inventory.values()),
            cash_copper=cash_copper,
            raw_liquid_cost_copper=raw_cost,
            finished_goods_cost_copper=fg_cost,
            liquid_cost_copper=liquid_cost_copper,
            potion_cost_copper=potion_cost_copper,
        )

    def read_append_only_snapshot_in_conn(self, conn: sqlite3.Connection) -> LedgerSnapshot:
        """Recompute balances directly from append-only ledger rows for invariant reconciliation."""
        acct_totals: dict[str, int] = {}
        for row in conn.execute(
            """
            SELECT a.code, COALESCE(SUM(p.amount_copper), 0) AS bal
            FROM accounts a
            LEFT JOIN gold_postings p ON p.account_id = a.id
            GROUP BY a.id, a.code
            """
        ):
            acct_totals[str(row["code"])] = int(row["bal"])

        cash_copper = acct_totals.get("shop_cash", 0)
        raw_cost = acct_totals.get("raw_liquid_inventory", 0)
        fg_cost = acct_totals.get("finished_goods_inventory", 0)

        liquid_ml: dict[Channel, int] = dict.fromkeys(CHANNELS, 0)
        liquid_cost_copper: dict[Channel, int] = dict.fromkeys(CHANNELS, 0)
        for row in conn.execute(
            """
            SELECT channel,
                   COALESCE(SUM(delta_ml), 0) AS total_ml,
                   COALESCE(SUM(delta_cost_copper), 0) AS total_cost
            FROM liquid_ledger
            GROUP BY channel
            """
        ):
            ch_val = str(row["channel"])
            for valid_ch in CHANNELS:
                if ch_val == valid_ch:
                    liquid_ml[valid_ch] = int(row["total_ml"])
                    liquid_cost_copper[valid_ch] = int(row["total_cost"])
                    break

        potion_inventory: dict[str, int] = {}
        potion_cost_copper: dict[str, int] = {}
        for row in conn.execute(
            """
            SELECT r.sku,
                   COALESCE(SUM(pl.delta_qty), 0) AS qty,
                   COALESCE(SUM(pl.delta_cost_copper), 0) AS cost
            FROM potion_recipes r
            LEFT JOIN potion_ledger pl ON pl.sku = r.sku
            GROUP BY r.sku
            ORDER BY r.sku
            """
        ):
            sku = str(row["sku"])
            potion_inventory[sku] = int(row["qty"])
            potion_cost_copper[sku] = int(row["cost"])

        cap_row = conn.execute(
            """
            SELECT
                COALESCE(SUM(potion_cap_delta), 0) AS potion_cap,
                COALESCE(SUM(ml_cap_delta), 0) AS ml_cap
            FROM capacity_ledger
            """
        ).fetchone()
        potion_capacity = int(cap_row["potion_cap"]) if cap_row is not None else 0
        ml_capacity = int(cap_row["ml_cap"]) if cap_row is not None else 0

        return LedgerSnapshot(
            gold=cash_copper // COPPER_PER_GOLD,
            liquid_ml=liquid_ml,
            potion_inventory=potion_inventory,
            potion_capacity=potion_capacity,
            ml_capacity=ml_capacity,
            total_ml=sum(liquid_ml.values()),
            total_potions=sum(potion_inventory.values()),
            cash_copper=cash_copper,
            raw_liquid_cost_copper=raw_cost,
            finished_goods_cost_copper=fg_cost,
            liquid_cost_copper=liquid_cost_copper,
            potion_cost_copper=potion_cost_copper,
        )

    def snapshot(self) -> LedgerSnapshot:
        with self.read_conn() as conn:
            return self.read_snapshot_in_conn(conn)

    def register_recipe(
        self,
        sku: str,
        name: str,
        mix: PotionMix,
        price_gold: int,
        *,
        active: bool = True,
    ) -> PotionRecipe:
        safe_sku = validate_sku(sku)
        safe_price = validate_price(price_gold)
        with self.write_tx() as conn:
            existing = conn.execute(
                "SELECT active FROM potion_recipes WHERE sku = ?", (safe_sku,)
            ).fetchone()
            if active:
                active_count_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM potion_recipes WHERE active = 1 AND sku != ?",
                    (safe_sku,),
                ).fetchone()
                active_count = int(active_count_row["c"]) if active_count_row is not None else 0
                if active_count >= MAX_ACTIVE_SKUS:
                    raise ValueError(f"Catalog may contain at most {MAX_ACTIVE_SKUS} active SKUs")

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO potion_recipes (sku, name, red, green, blue, dark, price_gold, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (safe_sku, name, mix.red, mix.green, mix.blue, mix.dark, safe_price, int(active)),
                )
            else:
                conn.execute(
                    """
                    UPDATE potion_recipes
                    SET name = ?, red = ?, green = ?, blue = ?, dark = ?, price_gold = ?, active = ?
                    WHERE sku = ?
                    """,
                    (name, mix.red, mix.green, mix.blue, mix.dark, safe_price, int(active), safe_sku),
                )
        return PotionRecipe(sku=safe_sku, name=name, mix=mix, price_gold=safe_price, active=active)

    def update_recipe_price(self, sku: str, price_gold: int, *, active: bool | None = None) -> PotionRecipe:
        safe_sku = validate_sku(sku)
        safe_price = validate_price(price_gold)
        with self.write_tx() as conn:
            row = conn.execute(
                "SELECT sku, name, red, green, blue, dark, active FROM potion_recipes WHERE sku = ?",
                (safe_sku,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown potion SKU: {safe_sku}")
            next_active = bool(row["active"]) if active is None else active
            if next_active and not bool(row["active"]):
                cnt_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM potion_recipes WHERE active = 1"
                ).fetchone()
                if cnt_row is not None and int(cnt_row["c"]) >= MAX_ACTIVE_SKUS:
                    raise ValueError(f"Catalog may contain at most {MAX_ACTIVE_SKUS} active SKUs")
            conn.execute(
                "UPDATE potion_recipes SET price_gold = ?, active = ? WHERE sku = ?",
                (safe_price, int(next_active), safe_sku),
            )
            return PotionRecipe(
                sku=safe_sku,
                name=str(row["name"]),
                mix=PotionMix(int(row["red"]), int(row["green"]), int(row["blue"]), int(row["dark"])),
                price_gold=safe_price,
                active=next_active,
            )

    def list_recipes(self, *, active_only: bool = False) -> list[PotionRecipe]:
        sql = "SELECT sku, name, red, green, blue, dark, price_gold, active FROM potion_recipes"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY sku"
        with self.read_conn() as conn:
            rows = conn.execute(sql).fetchall()
        return [
            PotionRecipe(
                sku=str(r["sku"]),
                name=str(r["name"]),
                mix=PotionMix(int(r["red"]), int(r["green"]), int(r["blue"]), int(r["dark"])),
                price_gold=int(r["price_gold"]),
                active=bool(r["active"]),
            )
            for r in rows
        ]

    def record_barrel_purchase(
        self,
        *,
        idempotency_key: str,
        channel: Channel,
        ml_added: int,
        total_cost: int,
        tick: int,
        virtual_ts_ms: int | None = None,
        description: str | None = None,
    ) -> WriteResult:
        if channel not in CHANNELS:
            raise ValueError(f"Unsupported liquid channel: {channel}")
        if ml_added <= 0 or total_cost < 0:
            raise ValueError("ml_added must be positive and total_cost must be non-negative")

        cost_copper = total_cost * COPPER_PER_GOLD
        req_hash = canonical_request_hash(
            "BARREL_BUY",
            {"channel": channel, "ml_added": ml_added, "total_cost": total_cost},
        )
        with self.write_tx() as conn:
            replayed_id = self.check_idempotent_replay(
                conn, idempotency_key=idempotency_key, entry_type="BARREL_BUY", request_hash=req_hash
            )
            if replayed_id is not None:
                return WriteResult(journal_entry_id=replayed_id, replayed=True)

            snap = self.read_snapshot_in_conn(conn)
            if cost_copper > snap.cash_copper:
                raise InsufficientFundsError(f"Barrel cost {total_cost} exceeds available gold {snap.gold}")
            if snap.total_ml + ml_added > snap.ml_capacity:
                raise LedgerCapacityError(
                    f"Adding {ml_added} ml exceeds capacity {snap.ml_capacity} (current {snap.total_ml} ml)"
                )

            entry_id = self.insert_journal_entry(
                conn,
                idempotency_key=idempotency_key,
                entry_type="BARREL_BUY",
                request_hash=req_hash,
                tick=tick,
                virtual_ts_ms=virtual_ts_ms,
                description=description or f"Purchased {ml_added} ml of {channel} liquid for {total_cost}g",
            )
            if cost_copper > 0:
                self.post_balanced_copper(
                    conn,
                    journal_entry_id=entry_id,
                    legs=[("raw_liquid_inventory", cost_copper), ("shop_cash", -cost_copper)],
                )
            conn.execute(
                """
                INSERT INTO liquid_ledger (journal_entry_id, channel, delta_ml, delta_cost_copper)
                VALUES (?, ?, ?, ?)
                """,
                (entry_id, channel, ml_added, cost_copper),
            )
            return WriteResult(journal_entry_id=entry_id, replayed=False)

    def record_bottling(
        self,
        *,
        idempotency_key: str,
        sku: str,
        quantity: int,
        tick: int,
        virtual_ts_ms: int | None = None,
    ) -> WriteResult:
        if quantity <= 0:
            raise ValueError("Bottling quantity must be positive")
        safe_sku = validate_sku(sku)
        req_hash = canonical_request_hash("BREW", {"sku": safe_sku, "quantity": quantity})

        with self.write_tx() as conn:
            replayed_id = self.check_idempotent_replay(
                conn, idempotency_key=idempotency_key, entry_type="BREW", request_hash=req_hash
            )
            if replayed_id is not None:
                return WriteResult(journal_entry_id=replayed_id, replayed=True)

            recipe_row = conn.execute(
                "SELECT name, red, green, blue, dark FROM potion_recipes WHERE sku = ?",
                (safe_sku,),
            ).fetchone()
            if recipe_row is None:
                raise KeyError(f"Unknown potion SKU: {safe_sku}")

            snap = self.read_snapshot_in_conn(conn)
            if snap.total_potions + quantity > snap.potion_capacity:
                raise LedgerCapacityError(
                    f"Brewing {quantity} potions exceeds capacity {snap.potion_capacity} (current {snap.total_potions})"
                )

            required: dict[Channel, int] = {
                "red": int(recipe_row["red"]) * quantity,
                "green": int(recipe_row["green"]) * quantity,
                "blue": int(recipe_row["blue"]) * quantity,
                "dark": int(recipe_row["dark"]) * quantity,
            }
            for ch, needed in required.items():
                if needed > snap.liquid_ml[ch]:
                    raise InsufficientInventoryError(
                        f"Need {needed} ml of {ch} liquid, only {snap.liquid_ml[ch]} ml on hand"
                    )

            channel_costs: dict[Channel, int] = {}
            total_brew_cost_copper = 0
            for ch, needed in required.items():
                if needed > 0:
                    allocated = allocate_mwac(snap.liquid_cost_copper[ch], snap.liquid_ml[ch], needed)
                    channel_costs[ch] = allocated
                    total_brew_cost_copper += allocated

            entry_id = self.insert_journal_entry(
                conn,
                idempotency_key=idempotency_key,
                entry_type="BREW",
                request_hash=req_hash,
                tick=tick,
                virtual_ts_ms=virtual_ts_ms,
                description=f"Brewed {quantity}x {recipe_row['name']} ({safe_sku})",
            )
            if total_brew_cost_copper > 0:
                self.post_balanced_copper(
                    conn,
                    journal_entry_id=entry_id,
                    legs=[
                        ("finished_goods_inventory", total_brew_cost_copper),
                        ("raw_liquid_inventory", -total_brew_cost_copper),
                    ],
                )
            for ch, needed in required.items():
                if needed > 0:
                    conn.execute(
                        """
                        INSERT INTO liquid_ledger (journal_entry_id, channel, delta_ml, delta_cost_copper)
                        VALUES (?, ?, ?, ?)
                        """,
                        (entry_id, ch, -needed, -channel_costs[ch]),
                    )
            conn.execute(
                """
                INSERT INTO potion_ledger (journal_entry_id, sku, delta_qty, delta_cost_copper)
                VALUES (?, ?, ?, ?)
                """,
                (entry_id, safe_sku, quantity, total_brew_cost_copper),
            )
            return WriteResult(journal_entry_id=entry_id, replayed=False)

    def record_inventory_writeoff(
        self,
        *,
        idempotency_key: str,
        sku: str,
        quantity: int,
        tick: int,
        virtual_ts_ms: int | None = None,
        reason: str = "SKU retirement clearance",
    ) -> WriteResult:
        """Write off obsolete bottled stock to COGS under GAAP perpetual inventory accounting."""
        safe_sku = validate_sku(sku)
        if quantity <= 0:
            raise ValueError("Write-off quantity must be positive")
        req_hash = canonical_request_hash("WRITEOFF", {"sku": safe_sku, "quantity": quantity})
        with self.write_tx() as conn:
            replayed_id = self.check_idempotent_replay(
                conn, idempotency_key=idempotency_key, entry_type="WRITEOFF", request_hash=req_hash
            )
            if replayed_id is not None:
                return WriteResult(journal_entry_id=replayed_id, replayed=True)

            snap = self.read_snapshot_in_conn(conn)
            on_hand = snap.potion_inventory.get(safe_sku, 0)
            if quantity > on_hand:
                raise InsufficientInventoryError(
                    f"Cannot write off {quantity} units of {safe_sku} because only {on_hand} remain on hand"
                )
            cost_copper = allocate_mwac(snap.potion_cost_copper.get(safe_sku, 0), on_hand, quantity)
            entry_id = self.insert_journal_entry(
                conn,
                idempotency_key=idempotency_key,
                entry_type="WRITEOFF",
                request_hash=req_hash,
                tick=tick,
                virtual_ts_ms=virtual_ts_ms,
                description=f"Wrote off {quantity}x {safe_sku} ({reason})",
            )
            if cost_copper > 0:
                self.post_balanced_copper(
                    conn,
                    journal_entry_id=entry_id,
                    legs=[
                        ("cogs", cost_copper),
                        ("finished_goods_inventory", -cost_copper),
                    ],
                )
            conn.execute(
                """
                INSERT INTO potion_ledger (journal_entry_id, sku, delta_qty, delta_cost_copper)
                VALUES (?, ?, ?, ?)
                """,
                (entry_id, safe_sku, -quantity, -cost_copper),
            )
            return WriteResult(journal_entry_id=entry_id, replayed=False)

    def record_capacity_upgrade(
        self,
        *,
        idempotency_key: str,
        potion_capacity_units: int,
        ml_capacity_units: int,
        tick: int,
        virtual_ts_ms: int | None = None,
    ) -> WriteResult:
        if potion_capacity_units < 0 or ml_capacity_units < 0:
            raise ValueError("Capacity upgrade units must be non-negative")
        total_units = potion_capacity_units + ml_capacity_units
        if total_units == 0:
            raise ValueError("At least one capacity unit must be purchased")
        total_cost = total_units * CAPACITY_COST_GOLD
        cost_copper = total_cost * COPPER_PER_GOLD
        req_hash = canonical_request_hash(
            "CAPACITY_BUY",
            {"potion_capacity_units": potion_capacity_units, "ml_capacity_units": ml_capacity_units},
        )

        with self.write_tx() as conn:
            replayed_id = self.check_idempotent_replay(
                conn, idempotency_key=idempotency_key, entry_type="CAPACITY_BUY", request_hash=req_hash
            )
            if replayed_id is not None:
                return WriteResult(journal_entry_id=replayed_id, replayed=True)

            snap = self.read_snapshot_in_conn(conn)
            if cost_copper > snap.cash_copper:
                raise InsufficientFundsError(f"Capacity cost {total_cost} exceeds available gold {snap.gold}")

            entry_id = self.insert_journal_entry(
                conn,
                idempotency_key=idempotency_key,
                entry_type="CAPACITY_BUY",
                request_hash=req_hash,
                tick=tick,
                virtual_ts_ms=virtual_ts_ms,
                description=(
                    f"Upgraded capacity (+{potion_capacity_units * POTION_CAPACITY_STEP} potions, "
                    f"+{ml_capacity_units * ML_CAPACITY_STEP} ml) for {total_cost}g"
                ),
            )
            self.post_balanced_copper(
                conn,
                journal_entry_id=entry_id,
                legs=[("storage_equipment", cost_copper), ("shop_cash", -cost_copper)],
            )
            conn.execute(
                """
                INSERT INTO capacity_ledger (journal_entry_id, potion_cap_delta, ml_cap_delta)
                VALUES (?, ?, ?)
                """,
                (
                    entry_id,
                    potion_capacity_units * POTION_CAPACITY_STEP,
                    ml_capacity_units * ML_CAPACITY_STEP,
                ),
            )
            return WriteResult(journal_entry_id=entry_id, replayed=False)

    def create_cart(self, *, customer_name: str, character_class: str, level: int, tick: int) -> int:
        with self.write_tx() as conn:
            cursor = conn.execute(
                """
                INSERT INTO carts (customer_name, character_class, level, tick)
                VALUES (?, ?, ?, ?)
                """,
                (customer_name, character_class, level, tick),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)

    def set_cart_item(self, *, cart_id: int, sku: str, quantity: int) -> None:
        if quantity <= 0:
            raise ValueError("Cart item quantity must be positive")
        safe_sku = validate_sku(sku)
        with self.write_tx() as conn:
            cart_row = conn.execute("SELECT checked_out FROM carts WHERE id = ?", (cart_id,)).fetchone()
            if cart_row is None:
                raise KeyError(f"Unknown cart id: {cart_id}")
            if bool(cart_row["checked_out"]):
                raise LedgerError(f"Cart {cart_id} is already checked out")

            recipe_row = conn.execute(
                "SELECT price_gold FROM potion_recipes WHERE sku = ?", (safe_sku,)
            ).fetchone()
            if recipe_row is None:
                raise KeyError(f"Unknown potion SKU: {safe_sku}")

            conn.execute(
                """
                INSERT INTO cart_items (cart_id, sku, quantity, unit_price_gold)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cart_id, sku) DO UPDATE SET
                    quantity = excluded.quantity,
                    unit_price_gold = excluded.unit_price_gold
                """,
                (cart_id, safe_sku, quantity, int(recipe_row["price_gold"])),
            )

    def checkout_cart(
        self,
        *,
        cart_id: int,
        idempotency_key: str,
        payment: str,
        tick: int,
        virtual_ts_ms: int | None = None,
    ) -> CheckoutResult:
        ts_ms = tick * MS_PER_TICK if virtual_ts_ms is None else virtual_ts_ms
        req_hash = canonical_request_hash("CHECKOUT", {"cart_id": cart_id, "payment": payment})
        with self.write_tx() as conn:
            replayed_id = self.check_idempotent_replay(
                conn, idempotency_key=idempotency_key, entry_type="CHECKOUT", request_hash=req_hash
            )
            if replayed_id is not None:
                totals = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(quantity), 0) AS qty,
                        COALESCE(SUM(line_item_total), 0) AS gold,
                        COALESCE(SUM(cogs_copper), 0) AS cogs
                    FROM order_line_items
                    WHERE journal_entry_id = ?
                    """,
                    (replayed_id,),
                ).fetchone()
                return CheckoutResult(
                    journal_entry_id=replayed_id,
                    replayed=True,
                    total_potions_bought=int(totals["qty"]) if totals is not None else 0,
                    total_gold_paid=int(totals["gold"]) if totals is not None else 0,
                    total_cogs_copper=int(totals["cogs"]) if totals is not None else 0,
                )

            cart_row = conn.execute(
                "SELECT id, customer_name, character_class, checked_out FROM carts WHERE id = ?",
                (cart_id,),
            ).fetchone()
            if cart_row is None:
                raise KeyError(f"Unknown cart id: {cart_id}")
            if bool(cart_row["checked_out"]):
                raise LedgerError(f"Cart {cart_id} was already checked out under a different key")

            items = conn.execute(
                """
                SELECT ci.sku, ci.quantity, ci.unit_price_gold, r.name AS potion_name
                FROM cart_items ci
                JOIN potion_recipes r ON r.sku = ci.sku
                WHERE ci.cart_id = ?
                ORDER BY ci.sku
                """,
                (cart_id,),
            ).fetchall()
            if not items:
                raise ValueError(f"Cart {cart_id} has no items")

            snap = self.read_snapshot_in_conn(conn)
            total_qty = 0
            total_gold = 0
            total_cogs_copper = 0
            item_cogs: list[int] = []
            for item in items:
                sku = str(item["sku"])
                qty = int(item["quantity"])
                available = snap.potion_inventory.get(sku, 0)
                if qty > available:
                    raise InsufficientInventoryError(
                        f"Checkout requested {qty}x {sku}, only {available} on hand"
                    )
                sku_cost = snap.potion_cost_copper.get(sku, 0)
                line_cogs = allocate_mwac(sku_cost, available, qty)
                item_cogs.append(line_cogs)
                total_qty += qty
                total_gold += qty * int(item["unit_price_gold"])
                total_cogs_copper += line_cogs

            entry_id = self.insert_journal_entry(
                conn,
                idempotency_key=idempotency_key,
                entry_type="CHECKOUT",
                request_hash=req_hash,
                tick=tick,
                virtual_ts_ms=ts_ms,
                description=f"Sale to {cart_row['customer_name']} ({total_qty} potions for {total_gold}g)",
            )
            rev_copper = total_gold * COPPER_PER_GOLD
            legs: list[tuple[str, int]] = [
                ("shop_cash", rev_copper),
                ("sales_revenue", -rev_copper),
            ]
            if total_cogs_copper > 0:
                legs.extend(
                    [
                        ("cogs", total_cogs_copper),
                        ("finished_goods_inventory", -total_cogs_copper),
                    ]
                )
            self.post_balanced_copper(conn, journal_entry_id=entry_id, legs=legs)

            for item, line_cogs in zip(items, item_cogs, strict=True):
                sku = str(item["sku"])
                qty = int(item["quantity"])
                line_total = qty * int(item["unit_price_gold"])
                conn.execute(
                    """
                    INSERT INTO potion_ledger (journal_entry_id, sku, delta_qty, delta_cost_copper)
                    VALUES (?, ?, ?, ?)
                    """,
                    (entry_id, sku, -qty, -line_cogs),
                )
                conn.execute(
                    """
                    INSERT INTO order_line_items (
                        journal_entry_id, cart_id, customer_name, character_class,
                        sku, potion_name, quantity, line_item_total, cogs_copper, tick, virtual_ts_ms
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry_id,
                        cart_id,
                        str(cart_row["customer_name"]),
                        str(cart_row["character_class"]),
                        sku,
                        str(item["potion_name"]),
                        qty,
                        line_total,
                        line_cogs,
                        tick,
                        ts_ms,
                    ),
                )

            conn.execute(
                """
                UPDATE carts
                SET checked_out = 1, checkout_journal_entry_id = ?, payment = ?
                WHERE id = ?
                """,
                (entry_id, payment, cart_id),
            )
            return CheckoutResult(
                journal_entry_id=entry_id,
                replayed=False,
                total_potions_bought=total_qty,
                total_gold_paid=total_gold,
                total_cogs_copper=total_cogs_copper,
            )

    def record_demand_event(
        self,
        *,
        virtual_ts_ms: int,
        tick: int,
        sku: str,
        character_class: str,
        qty_demanded: int,
        qty_fulfilled: int,
        unit_price_gold: int,
        est_unit_cost_copper: int = 0,
    ) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO demand_events (
                    virtual_ts_ms, tick, sku, character_class,
                    qty_demanded, qty_fulfilled, unit_price_gold, est_unit_cost_copper
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    virtual_ts_ms,
                    tick,
                    sku,
                    character_class,
                    qty_demanded,
                    qty_fulfilled,
                    unit_price_gold,
                    est_unit_cost_copper,
                ),
            )

    def record_visit_event(
        self,
        *,
        virtual_ts_ms: int,
        tick: int,
        season: int,
        week: int,
        day_index: int,
        hour: int,
        event: str,
        character_class: str,
        level: int,
        sku: str,
        red: int,
        green: int,
        blue: int,
        dark: int,
        price_gold: int,
        class_reputation: float,
        trailing_class_visits: float,
        in_stock: int,
        purchased: int,
        gold_paid: int,
        predicted_buy_prob: float = 0.5,
        active_policy_id: str = "heuristic",
    ) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO visit_events (
                    virtual_ts_ms, tick, season, week, day_index, hour, event,
                    character_class, level, sku, red, green, blue, dark,
                    price_gold, class_reputation, trailing_class_visits,
                    in_stock, purchased, gold_paid, predicted_buy_prob, active_policy_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    virtual_ts_ms,
                    tick,
                    season,
                    week,
                    day_index,
                    hour,
                    event,
                    character_class,
                    level,
                    sku,
                    red,
                    green,
                    blue,
                    dark,
                    price_gold,
                    class_reputation,
                    trailing_class_visits,
                    in_stock,
                    purchased,
                    gold_paid,
                    predicted_buy_prob,
                    active_policy_id,
                ),
            )

    def apply_guarded_price_update(
        self,
        *,
        idempotency_key: str,
        sku: str,
        new_price_gold: int,
        reason: str,
        max_step_fraction: float = 0.35,
    ) -> GuardedPriceUpdateResult:
        """Enforce price step limits and persistent idempotency atomically inside BEGIN IMMEDIATE."""
        safe_sku = validate_sku(sku)
        safe_price = validate_price(new_price_gold)
        req_hash = canonical_request_hash(
            "PRICE_UPDATE", {"sku": safe_sku, "new_price_gold": safe_price}
        )
        with self.write_tx() as conn:
            existing = conn.execute(
                """
                SELECT request_hash, sku, old_price_gold, new_price_gold, reason
                FROM catalog_write_audit
                WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != req_hash:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' was already used for a different price update"
                    )
                return GuardedPriceUpdateResult(
                    replayed=True,
                    sku=str(existing["sku"]),
                    old_price_gold=int(existing["old_price_gold"]),
                    new_price_gold=int(existing["new_price_gold"]),
                    idempotency_key=idempotency_key,
                    reason=str(existing["reason"]),
                )

            row = conn.execute(
                "SELECT price_gold FROM potion_recipes WHERE sku = ?", (safe_sku,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown SKU: {safe_sku}")
            current_price = int(row["price_gold"])
            max_delta = max(1.0, current_price * max_step_fraction)
            if abs(safe_price - current_price) > max_delta:
                pct = round(max_step_fraction * 100)
                raise ValueError(
                    f"Price swing from {current_price}g to {safe_price}g exceeds the {pct}% max-step guard."
                )

            conn.execute(
                "UPDATE potion_recipes SET price_gold = ? WHERE sku = ?",
                (safe_price, safe_sku),
            )
            conn.execute(
                """
                INSERT INTO catalog_write_audit (
                    idempotency_key, request_hash, sku, old_price_gold, new_price_gold, reason
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (idempotency_key, req_hash, safe_sku, current_price, safe_price, reason),
            )
            return GuardedPriceUpdateResult(
                replayed=False,
                sku=safe_sku,
                old_price_gold=current_price,
                new_price_gold=safe_price,
                idempotency_key=idempotency_key,
                reason=reason,
            )

    # --- Pure SQL GAAP Financial Statements ---

    def trial_balance(self, *, as_of_ts_ms: int | None = None) -> list[TrialBalanceRow]:
        with self.read_conn() as conn:
            if as_of_ts_ms is None:
                rows = conn.execute(
                    """
                    SELECT
                        a.code,
                        a.account_type,
                        COALESCE(SUM(CASE WHEN gp.amount_copper > 0 THEN gp.amount_copper ELSE 0 END), 0) AS dr,
                        COALESCE(SUM(CASE WHEN gp.amount_copper < 0 THEN -gp.amount_copper ELSE 0 END), 0) AS cr,
                        COALESCE(SUM(gp.amount_copper), 0) AS net
                    FROM accounts a
                    LEFT JOIN gold_postings gp ON gp.account_id = a.id
                    GROUP BY a.id, a.code, a.account_type
                    ORDER BY a.code
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        a.code,
                        a.account_type,
                        COALESCE(SUM(CASE WHEN sub.amount_copper > 0 THEN sub.amount_copper ELSE 0 END), 0) AS dr,
                        COALESCE(SUM(CASE WHEN sub.amount_copper < 0 THEN -sub.amount_copper ELSE 0 END), 0) AS cr,
                        COALESCE(SUM(sub.amount_copper), 0) AS net
                    FROM accounts a
                    LEFT JOIN (
                        SELECT gp.account_id, gp.amount_copper
                        FROM gold_postings gp
                        JOIN journal_entries je ON je.id = gp.journal_entry_id
                        WHERE je.virtual_ts_ms <= ?
                    ) sub ON sub.account_id = a.id
                    GROUP BY a.id, a.code, a.account_type
                    ORDER BY a.code
                    """,
                    (as_of_ts_ms,),
                ).fetchall()
        return [
            TrialBalanceRow(
                code=str(r["code"]),
                account_type=str(r["account_type"]),
                debit_copper=int(r["dr"]),
                credit_copper=int(r["cr"]),
                net_copper=int(r["net"]),
            )
            for r in rows
        ]

    def income_statement_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        start_ts_ms: int = 0,
        end_ts_ms: int | None = None,
    ) -> IncomeStatement:
        if end_ts_ms is None:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN a.code = 'sales_revenue' THEN -gp.amount_copper ELSE 0 END), 0) AS rev,
                    COALESCE(SUM(CASE WHEN a.code = 'cogs' THEN gp.amount_copper ELSE 0 END), 0) AS cogs,
                    COALESCE(SUM(CASE WHEN a.account_type = 'expense' AND a.code != 'cogs' THEN gp.amount_copper ELSE 0 END), 0) AS opex
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE je.virtual_ts_ms >= ?
                """,
                (start_ts_ms,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN a.code = 'sales_revenue' THEN -gp.amount_copper ELSE 0 END), 0) AS rev,
                    COALESCE(SUM(CASE WHEN a.code = 'cogs' THEN gp.amount_copper ELSE 0 END), 0) AS cogs,
                    COALESCE(SUM(CASE WHEN a.account_type = 'expense' AND a.code != 'cogs' THEN gp.amount_copper ELSE 0 END), 0) AS opex
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE je.virtual_ts_ms BETWEEN ? AND ?
                """,
                (start_ts_ms, end_ts_ms),
            ).fetchone()
        rev = int(row["rev"]) if row is not None else 0
        cogs = int(row["cogs"]) if row is not None else 0
        opex = int(row["opex"]) if row is not None else 0
        gross = rev - cogs
        return IncomeStatement(
            revenue_copper=rev,
            cogs_copper=cogs,
            gross_profit_copper=gross,
            opex_copper=opex,
            net_income_copper=gross - opex,
        )

    def income_statement(self, *, start_ts_ms: int = 0, end_ts_ms: int | None = None) -> IncomeStatement:
        with self.read_conn() as conn:
            return self.income_statement_in_conn(conn, start_ts_ms=start_ts_ms, end_ts_ms=end_ts_ms)

    def balance_sheet_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        as_of_ts_ms: int | None = None,
    ) -> BalanceSheet:
        if as_of_ts_ms is None:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN a.code = 'shop_cash' THEN gp.amount_copper ELSE 0 END), 0) AS cash,
                    COALESCE(SUM(CASE WHEN a.code = 'raw_liquid_inventory' THEN gp.amount_copper ELSE 0 END), 0) AS raw_inv,
                    COALESCE(SUM(CASE WHEN a.code = 'finished_goods_inventory' THEN gp.amount_copper ELSE 0 END), 0) AS fg_inv,
                    COALESCE(SUM(CASE WHEN a.code = 'storage_equipment' THEN gp.amount_copper ELSE 0 END), 0) AS equip,
                    COALESCE(SUM(CASE WHEN a.account_type = 'liability' THEN -gp.amount_copper ELSE 0 END), 0) AS liab,
                    COALESCE(SUM(CASE WHEN a.code = 'owner_equity' THEN -gp.amount_copper ELSE 0 END), 0) AS cap,
                    COALESCE(SUM(CASE WHEN a.account_type IN ('revenue', 'expense') THEN -gp.amount_copper ELSE 0 END), 0) AS re
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                """
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN a.code = 'shop_cash' THEN gp.amount_copper ELSE 0 END), 0) AS cash,
                    COALESCE(SUM(CASE WHEN a.code = 'raw_liquid_inventory' THEN gp.amount_copper ELSE 0 END), 0) AS raw_inv,
                    COALESCE(SUM(CASE WHEN a.code = 'finished_goods_inventory' THEN gp.amount_copper ELSE 0 END), 0) AS fg_inv,
                    COALESCE(SUM(CASE WHEN a.code = 'storage_equipment' THEN gp.amount_copper ELSE 0 END), 0) AS equip,
                    COALESCE(SUM(CASE WHEN a.account_type = 'liability' THEN -gp.amount_copper ELSE 0 END), 0) AS liab,
                    COALESCE(SUM(CASE WHEN a.code = 'owner_equity' THEN -gp.amount_copper ELSE 0 END), 0) AS cap,
                    COALESCE(SUM(CASE WHEN a.account_type IN ('revenue', 'expense') THEN -gp.amount_copper ELSE 0 END), 0) AS re
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE je.virtual_ts_ms <= ?
                """,
                (as_of_ts_ms,),
            ).fetchone()
        cash = int(row["cash"]) if row is not None else 0
        raw_inv = int(row["raw_inv"]) if row is not None else 0
        fg_inv = int(row["fg_inv"]) if row is not None else 0
        equip = int(row["equip"]) if row is not None else 0
        liab = int(row["liab"]) if row is not None else 0
        cap = int(row["cap"]) if row is not None else 0
        re_val = int(row["re"]) if row is not None else 0
        return BalanceSheet(
            cash_copper=cash,
            raw_liquid_inventory_copper=raw_inv,
            finished_goods_inventory_copper=fg_inv,
            storage_equipment_copper=equip,
            total_assets_copper=cash + raw_inv + fg_inv + equip,
            total_liabilities_copper=liab,
            paid_in_capital_copper=cap,
            retained_earnings_copper=re_val,
            total_equity_copper=cap + re_val,
        )

    def balance_sheet(self, *, as_of_ts_ms: int | None = None) -> BalanceSheet:
        with self.read_conn() as conn:
            return self.balance_sheet_in_conn(conn, as_of_ts_ms=as_of_ts_ms)

    def cash_flow_statement_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        start_ts_ms: int = 0,
        end_ts_ms: int | None = None,
    ) -> CashFlowStatement:
        if end_ts_ms is None:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN je.entry_type IN ('CHECKOUT', 'BARREL_BUY') THEN gp.amount_copper ELSE 0 END), 0) AS ocf,
                    COALESCE(SUM(CASE WHEN je.entry_type = 'CAPACITY_BUY' THEN gp.amount_copper ELSE 0 END), 0) AS icf,
                    COALESCE(SUM(CASE WHEN je.entry_type = 'SEED' THEN gp.amount_copper ELSE 0 END), 0) AS fcf
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code = 'shop_cash' AND je.virtual_ts_ms >= ?
                """,
                (start_ts_ms,),
            ).fetchone()
            inv_row = conn.execute(
                """
                SELECT COALESCE(SUM(gp.amount_copper), 0) AS delta_inv
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code IN ('raw_liquid_inventory', 'finished_goods_inventory')
                  AND je.virtual_ts_ms >= ?
                """,
                (start_ts_ms,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN je.entry_type IN ('CHECKOUT', 'BARREL_BUY') THEN gp.amount_copper ELSE 0 END), 0) AS ocf,
                    COALESCE(SUM(CASE WHEN je.entry_type = 'CAPACITY_BUY' THEN gp.amount_copper ELSE 0 END), 0) AS icf,
                    COALESCE(SUM(CASE WHEN je.entry_type = 'SEED' THEN gp.amount_copper ELSE 0 END), 0) AS fcf
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code = 'shop_cash' AND je.virtual_ts_ms BETWEEN ? AND ?
                """,
                (start_ts_ms, end_ts_ms),
            ).fetchone()
            inv_row = conn.execute(
                """
                SELECT COALESCE(SUM(gp.amount_copper), 0) AS delta_inv
                FROM gold_postings gp
                JOIN accounts a ON a.id = gp.account_id
                JOIN journal_entries je ON je.id = gp.journal_entry_id
                WHERE a.code IN ('raw_liquid_inventory', 'finished_goods_inventory')
                  AND je.virtual_ts_ms BETWEEN ? AND ?
                """,
                (start_ts_ms, end_ts_ms),
            ).fetchone()

        ocf_direct = int(row["ocf"]) if row is not None else 0
        icf = int(row["icf"]) if row is not None else 0
        fcf = int(row["fcf"]) if row is not None else 0
        delta_inv = int(inv_row["delta_inv"]) if inv_row is not None else 0

        pnl = self.income_statement_in_conn(conn, start_ts_ms=start_ts_ms, end_ts_ms=end_ts_ms)
        ocf_indirect = pnl.net_income_copper - delta_inv

        return CashFlowStatement(
            operating_cash_flow_direct_copper=ocf_direct,
            operating_cash_flow_indirect_copper=ocf_indirect,
            investing_cash_flow_copper=icf,
            financing_cash_flow_copper=fcf,
            net_cash_change_copper=ocf_direct + icf + fcf,
            reconciled=(ocf_direct == ocf_indirect),
        )

    def cash_flow_statement(
        self,
        *,
        start_ts_ms: int = 0,
        end_ts_ms: int | None = None,
    ) -> CashFlowStatement:
        with self.read_conn() as conn:
            return self.cash_flow_statement_in_conn(conn, start_ts_ms=start_ts_ms, end_ts_ms=end_ts_ms)

    def search_orders(
        self,
        *,
        customer_name: str = "",
        potion_sku: str = "",
        page: int = 1,
        page_size: int = 10,
        sort_col: SortColumn = "timestamp",
        sort_order: SortOrder = "desc",
    ) -> OrderSearchPage:
        if page < 1:
            raise ValueError("page must be >= 1")
        if sort_col not in ORDER_SORT_SQL:
            raise ValueError(f"Unsupported sort_col: {sort_col}")
        direction = "ASC" if sort_order == "asc" else "DESC"

        clauses: list[str] = []
        params: list[object] = []
        if customer_name.strip():
            clauses.append("LOWER(customer_name) LIKE ?")
            params.append(f"%{customer_name.strip().lower()}%")
        if potion_sku.strip():
            clauses.append("(LOWER(sku) LIKE ? OR LOWER(potion_name) LIKE ?)")
            term = f"%{potion_sku.strip().lower()}%"
            params.extend([term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_expr = ORDER_SORT_SQL[sort_col]
        offset = (page - 1) * page_size

        with self.read_conn() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS c FROM order_line_items {where_sql}",
                params,
            ).fetchone()
            total_count = int(total_row["c"]) if total_row is not None else 0

            rows = conn.execute(
                f"""
                SELECT id, sku, potion_name, customer_name, character_class,
                       quantity, line_item_total, cogs_copper, tick, created_at
                FROM order_line_items
                {where_sql}
                ORDER BY {order_expr} {direction}, id {direction}
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        results = [
            OrderLineItem(
                line_item_id=int(r["id"]),
                sku=str(r["sku"]),
                item_sku=f"{int(r['quantity'])} {r['potion_name']}",
                potion_name=str(r["potion_name"]),
                customer_name=str(r["customer_name"]),
                character_class=str(r["character_class"]),
                quantity=int(r["quantity"]),
                line_item_total=int(r["line_item_total"]),
                cogs_copper=int(r["cogs_copper"]),
                tick=int(r["tick"]),
                timestamp=str(r["created_at"]),
            )
            for r in rows
        ]
        previous_token = str(page - 1) if page > 1 else ""
        next_token = str(page + 1) if offset + len(results) < total_count else ""
        return OrderSearchPage(
            previous=previous_token,
            next=next_token,
            total_count=total_count,
            results=results,
        )

    def recent_journal_entries(self, limit: int = 30) -> list[JournalEntrySummary]:
        with self.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT
                    je.id,
                    je.idempotency_key,
                    je.entry_type,
                    je.tick,
                    je.virtual_ts_ms,
                    je.description,
                    je.created_at,
                    COALESCE(SUM(CASE WHEN a.code = 'shop_cash' THEN gp.amount_copper ELSE 0 END), 0)
                        AS cash_delta_copper
                FROM journal_entries je
                LEFT JOIN gold_postings gp ON gp.journal_entry_id = je.id
                LEFT JOIN accounts a ON a.id = gp.account_id
                GROUP BY je.id
                ORDER BY je.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            JournalEntrySummary(
                id=int(r["id"]),
                idempotency_key=str(r["idempotency_key"]),
                entry_type=str(r["entry_type"]),
                tick=int(r["tick"]),
                virtual_ts_ms=int(r["virtual_ts_ms"]),
                description=str(r["description"]),
                cash_delta_copper=int(r["cash_delta_copper"]),
                cash_delta_gold=int(r["cash_delta_copper"]) // COPPER_PER_GOLD,
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def verify_invariants(self) -> InvariantReport:
        with self.read_conn() as conn:
            unbalanced_row = conn.execute(
                """
                SELECT COUNT(*) AS bad
                FROM (
                    SELECT journal_entry_id, SUM(amount_copper) AS net
                    FROM gold_postings
                    GROUP BY journal_entry_id
                    HAVING net != 0
                )
                """
            ).fetchone()
            unbalanced = int(unbalanced_row["bad"]) if unbalanced_row is not None else 0
            projected = self.read_snapshot_in_conn(conn)
            recomputed = self.read_append_only_snapshot_in_conn(conn)
            bs = self.balance_sheet_in_conn(conn)
            cf = self.cash_flow_statement_in_conn(conn)

        projection_drift = projected != recomputed
        bs_balanced = bs.total_assets_copper == (bs.total_liabilities_copper + bs.total_equity_copper)
        raw_subledger = sum(recomputed.liquid_cost_copper.values())
        fg_subledger = sum(recomputed.potion_cost_copper.values())
        subledger_ok = (
            raw_subledger == recomputed.raw_liquid_cost_copper
            and fg_subledger == recomputed.finished_goods_cost_copper
        )

        snap = recomputed
        neg_channels = [str(ch) for ch, ml in snap.liquid_ml.items() if ml < 0]
        neg_skus = [sku for sku, qty in snap.potion_inventory.items() if qty < 0]
        ml_over = snap.total_ml > snap.ml_capacity
        potions_over = snap.total_potions > snap.potion_capacity
        neg_gold = snap.cash_copper < 0
        ok = (
            unbalanced == 0
            and not projection_drift
            and bs_balanced
            and subledger_ok
            and cf.reconciled
            and not neg_gold
            and not neg_channels
            and not neg_skus
            and not ml_over
            and not potions_over
        )
        return InvariantReport(
            ok=ok,
            unbalanced_journal_entries=unbalanced,
            negative_gold=neg_gold,
            negative_liquid_channels=neg_channels,
            negative_potion_skus=neg_skus,
            ml_over_capacity=ml_over,
            potions_over_capacity=potions_over,
            projection_drift=projection_drift,
            balance_sheet_balanced=bs_balanced,
            subledger_gl_reconciled=subledger_ok,
            cash_flow_reconciled=cf.reconciled,
        )
