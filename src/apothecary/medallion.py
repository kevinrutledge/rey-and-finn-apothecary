"""Local Medallion pipeline (Bronze -> Silver -> Gold) inside SQLite WAL.

Rebuilds typed Silver features at decision time, quarantines malformed Bronze rows,
and populates Gold business marts reconciled to the General Ledger deterministically
and idempotently from immutable Bronze tables using Pydantic v2 contracts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field, ValidationError, model_validator

from apothecary.analytics import (
    MS_PER_VIRTUAL_DAY,
    compute_business_metrics_in_conn,
)
from apothecary.ledger import COPPER_PER_GOLD, ApothecaryLedger
from apothecary.world import ADVENTURER_CLASSES, WORLD_EVENTS

__all__ = [
    "ClassTelemetryRow",
    "DailyPnlRow",
    "MedallionRebuildReport",
    "SilverVisitContract",
    "SkuVelocityRow",
    "read_medallion_summary",
    "rebuild_analytics",
]

VALID_CLASSES = frozenset(ADVENTURER_CLASSES)
VALID_EVENTS = frozenset(WORLD_EVENTS)

MEDALLION_DDL = """
CREATE TABLE IF NOT EXISTS silver_visit_features (
    bronze_row_id INTEGER PRIMARY KEY,
    virtual_ts_ms INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    day_num INTEGER NOT NULL,
    season INTEGER NOT NULL,
    event TEXT NOT NULL,
    character_class TEXT NOT NULL,
    level INTEGER NOT NULL,
    sku TEXT NOT NULL,
    red INTEGER NOT NULL,
    green INTEGER NOT NULL,
    blue INTEGER NOT NULL,
    dark INTEGER NOT NULL,
    price_gold INTEGER NOT NULL,
    class_reputation REAL NOT NULL,
    trailing_class_visits REAL NOT NULL,
    in_stock INTEGER NOT NULL,
    purchased INTEGER NOT NULL,
    gold_paid INTEGER NOT NULL,
    predicted_buy_prob REAL NOT NULL,
    active_policy_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS silver_ledger_events (
    journal_entry_id INTEGER PRIMARY KEY,
    virtual_ts_ms INTEGER NOT NULL,
    day_num INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    entry_type TEXT NOT NULL,
    revenue_copper INTEGER NOT NULL,
    cogs_copper INTEGER NOT NULL,
    capex_copper INTEGER NOT NULL,
    cash_delta_copper INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS silver_quarantine (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_table TEXT NOT NULL,
    source_row_id INTEGER NOT NULL,
    error_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gold_daily_pnl (
    day_num INTEGER PRIMARY KEY,
    revenue_gold REAL NOT NULL,
    cogs_gold REAL NOT NULL,
    gross_profit_gold REAL NOT NULL,
    capex_gold REAL NOT NULL,
    net_cash_flow_gold REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS gold_sku_velocity (
    sku TEXT PRIMARY KEY,
    potion_name TEXT NOT NULL,
    units_sold INTEGER NOT NULL,
    revenue_gold REAL NOT NULL,
    cogs_gold REAL NOT NULL,
    gross_profit_gold REAL NOT NULL,
    gmroi REAL NOT NULL,
    unit_fill_rate REAL NOT NULL,
    stockout_units INTEGER NOT NULL,
    lost_gross_profit_gold REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS gold_class_telemetry (
    character_class TEXT PRIMARY KEY,
    visits INTEGER NOT NULL,
    purchases INTEGER NOT NULL,
    conversion_rate REAL NOT NULL,
    avg_price_gold REAL NOT NULL,
    mean_brier REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS medallion_watermarks (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    last_journal_id INTEGER NOT NULL,
    last_visit_id INTEGER NOT NULL,
    last_demand_id INTEGER NOT NULL,
    bronze_journal_rows INTEGER NOT NULL,
    bronze_visit_rows INTEGER NOT NULL,
    bronze_demand_rows INTEGER NOT NULL,
    silver_visit_rows INTEGER NOT NULL,
    silver_ledger_rows INTEGER NOT NULL,
    quarantined_rows INTEGER NOT NULL,
    pnl_reconciles_with_gl INTEGER NOT NULL,
    gold_sha256 TEXT NOT NULL
);
"""


class SilverVisitContract(BaseModel):
    """Strict Pydantic v2 contract validating Bronze visit_events before Silver promotion."""

    bronze_row_id: int
    virtual_ts_ms: int = Field(ge=0)
    tick: int = Field(ge=0)
    season: int = Field(ge=1)
    event: str
    character_class: str
    level: int = Field(ge=1, le=20)
    sku: str = Field(min_length=1, max_length=20)
    red: int = Field(ge=0, le=100)
    green: int = Field(ge=0, le=100)
    blue: int = Field(ge=0, le=100)
    dark: int = Field(ge=0, le=100)
    price_gold: int = Field(ge=1, le=500)
    class_reputation: float = Field(ge=0.0, le=1.0)
    trailing_class_visits: float = Field(ge=0.0)
    in_stock: int = Field(ge=0, le=1)
    purchased: int = Field(ge=0, le=1)
    gold_paid: int = Field(ge=0)
    predicted_buy_prob: float = Field(ge=0.0, le=1.0)
    active_policy_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_domain_rules(self) -> SilverVisitContract:
        if self.red + self.green + self.blue + self.dark != 100:
            raise ValueError("Channel mix must sum to exactly 100 ml")
        if self.character_class not in VALID_CLASSES:
            raise ValueError(f"Unsupported character_class: {self.character_class}")
        if self.event not in VALID_EVENTS:
            raise ValueError(f"Unsupported world event: {self.event}")
        return self


@dataclass(frozen=True)
class DailyPnlRow:
    day_num: int
    revenue_gold: float
    cogs_gold: float
    gross_profit_gold: float
    capex_gold: float
    net_cash_flow_gold: float


@dataclass(frozen=True)
class SkuVelocityRow:
    sku: str
    potion_name: str
    units_sold: int
    revenue_gold: float
    cogs_gold: float
    gross_profit_gold: float
    gmroi: float
    unit_fill_rate: float
    stockout_units: int
    lost_gross_profit_gold: float


@dataclass(frozen=True)
class ClassTelemetryRow:
    character_class: str
    visits: int
    purchases: int
    conversion_rate: float
    avg_price_gold: float
    mean_brier: float


@dataclass(frozen=True)
class MedallionRebuildReport:
    bronze_journal_rows: int
    bronze_visit_rows: int
    bronze_demand_rows: int
    silver_visit_rows: int
    silver_ledger_rows: int
    quarantined_rows: int
    pnl_reconciles_with_gl: bool
    gold_sha256: str
    daily_pnl: list[DailyPnlRow]
    sku_velocity: list[SkuVelocityRow]
    class_telemetry: list[ClassTelemetryRow]


def ensure_medallion_tables(conn: sqlite3.Connection) -> None:
    for stmt in MEDALLION_DDL.split(";"):
        cleaned = stmt.strip()
        if cleaned:
            conn.execute(cleaned)


def compute_gold_checksum(
    daily_pnl: list[DailyPnlRow],
    sku_velocity: list[SkuVelocityRow],
    class_telemetry: list[ClassTelemetryRow],
) -> str:
    payload = {
        "daily_pnl": [asdict(r) for r in daily_pnl],
        "sku_velocity": [asdict(r) for r in sku_velocity],
        "class_telemetry": [asdict(r) for r in class_telemetry],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def rebuild_analytics(ledger: ApothecaryLedger) -> MedallionRebuildReport:
    """Idempotently rebuild all Silver and Gold analytics tables in one atomic transaction."""
    with ledger.write_tx() as conn:
        ensure_medallion_tables(conn)
        for tbl in (
            "silver_visit_features",
            "silver_ledger_events",
            "silver_quarantine",
            "gold_daily_pnl",
            "gold_sku_velocity",
            "gold_class_telemetry",
        ):
            conn.execute(f"DELETE FROM {tbl}")

        biz = compute_business_metrics_in_conn(ledger, conn)
        bronze_journal = int(conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()[0])
        bronze_demand = int(conn.execute("SELECT COUNT(*) FROM demand_events").fetchone()[0])

        # 1. Bronze visit_events -> Silver contract validation + Quarantine dead-letter table.
        raw_visits = conn.execute(
            """
            SELECT id, virtual_ts_ms, tick, season, event, character_class, level,
                   sku, red, green, blue, dark, price_gold, class_reputation,
                   trailing_class_visits, in_stock, purchased, gold_paid,
                   predicted_buy_prob, active_policy_id
            FROM visit_events
            ORDER BY id ASC
            """
        ).fetchall()

        valid_visit_count = 0
        quarantined_count = 0
        for row in raw_visits:
            try:
                v = SilverVisitContract(
                    bronze_row_id=int(row["id"]),
                    virtual_ts_ms=int(row["virtual_ts_ms"]),
                    tick=int(row["tick"]),
                    season=int(row["season"]),
                    event=str(row["event"]),
                    character_class=str(row["character_class"]),
                    level=int(row["level"]),
                    sku=str(row["sku"]),
                    red=int(row["red"]),
                    green=int(row["green"]),
                    blue=int(row["blue"]),
                    dark=int(row["dark"]),
                    price_gold=int(row["price_gold"]),
                    class_reputation=float(row["class_reputation"]),
                    trailing_class_visits=float(row["trailing_class_visits"]),
                    in_stock=int(row["in_stock"]),
                    purchased=int(row["purchased"]),
                    gold_paid=int(row["gold_paid"]),
                    predicted_buy_prob=float(row["predicted_buy_prob"]),
                    active_policy_id=str(row["active_policy_id"]),
                )
            except ValidationError as exc:
                quarantined_count += 1
                conn.execute(
                    """
                    INSERT INTO silver_quarantine (source_table, source_row_id, error_json)
                    VALUES ('visit_events', ?, ?)
                    """,
                    (int(row["id"]), exc.json()),
                )
                continue

            valid_visit_count += 1
            day_num = v.virtual_ts_ms // MS_PER_VIRTUAL_DAY
            conn.execute(
                """
                INSERT INTO silver_visit_features (
                    bronze_row_id, virtual_ts_ms, tick, day_num, season, event,
                    character_class, level, sku, red, green, blue, dark, price_gold,
                    class_reputation, trailing_class_visits, in_stock, purchased,
                    gold_paid, predicted_buy_prob, active_policy_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    v.bronze_row_id,
                    v.virtual_ts_ms,
                    v.tick,
                    day_num,
                    v.season,
                    v.event,
                    v.character_class,
                    v.level,
                    v.sku,
                    v.red,
                    v.green,
                    v.blue,
                    v.dark,
                    v.price_gold,
                    v.class_reputation,
                    v.trailing_class_visits,
                    v.in_stock,
                    v.purchased,
                    v.gold_paid,
                    v.predicted_buy_prob,
                    v.active_policy_id,
                ),
            )

        # 2. Bronze journal_entries + gold_postings -> Silver ledger events.
        conn.execute(
            """
            INSERT INTO silver_ledger_events (
                journal_entry_id, virtual_ts_ms, day_num, tick, entry_type,
                revenue_copper, cogs_copper, capex_copper, cash_delta_copper
            )
            SELECT
                je.id,
                je.virtual_ts_ms,
                je.virtual_ts_ms / ?,
                je.tick,
                je.entry_type,
                COALESCE(SUM(CASE WHEN a.code = 'sales_revenue' THEN -gp.amount_copper ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN a.code = 'cogs' THEN gp.amount_copper ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN a.code = 'storage_equipment' THEN gp.amount_copper ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN a.code = 'shop_cash' THEN gp.amount_copper ELSE 0 END), 0)
            FROM journal_entries je
            LEFT JOIN gold_postings gp ON gp.journal_entry_id = je.id
            LEFT JOIN accounts a ON a.id = gp.account_id
            GROUP BY je.id
            ORDER BY je.id ASC
            """,
            (MS_PER_VIRTUAL_DAY,),
        )
        silver_ledger_count = int(conn.execute("SELECT COUNT(*) FROM silver_ledger_events").fetchone()[0])

        # 3. Gold Daily P&L mart.
        daily_rows_raw = conn.execute(
            """
            SELECT
                day_num,
                SUM(revenue_copper) AS rev_cp,
                SUM(cogs_copper) AS cogs_cp,
                SUM(capex_copper) AS capex_cp,
                SUM(cash_delta_copper) AS cash_cp
            FROM silver_ledger_events
            GROUP BY day_num
            ORDER BY day_num ASC
            """
        ).fetchall()

        daily_pnl: list[DailyPnlRow] = []
        gold_rev_cp = 0
        gold_cogs_cp = 0
        for r in daily_rows_raw:
            rev_cp = int(r["rev_cp"])
            cogs_cp = int(r["cogs_cp"])
            capex_cp = int(r["capex_cp"])
            cash_cp = int(r["cash_cp"])
            gold_rev_cp += rev_cp
            gold_cogs_cp += cogs_cp
            row_obj = DailyPnlRow(
                day_num=int(r["day_num"]),
                revenue_gold=round(rev_cp / float(COPPER_PER_GOLD), 2),
                cogs_gold=round(cogs_cp / float(COPPER_PER_GOLD), 2),
                gross_profit_gold=round((rev_cp - cogs_cp) / float(COPPER_PER_GOLD), 2),
                capex_gold=round(capex_cp / float(COPPER_PER_GOLD), 2),
                net_cash_flow_gold=round(cash_cp / float(COPPER_PER_GOLD), 2),
            )
            daily_pnl.append(row_obj)
            conn.execute(
                """
                INSERT INTO gold_daily_pnl (
                    day_num, revenue_gold, cogs_gold, gross_profit_gold, capex_gold, net_cash_flow_gold
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    row_obj.day_num,
                    row_obj.revenue_gold,
                    row_obj.cogs_gold,
                    row_obj.gross_profit_gold,
                    row_obj.capex_gold,
                    row_obj.net_cash_flow_gold,
                ),
            )

        # 4. Gold SKU velocity & GMROI mart.
        sku_velocity: list[SkuVelocityRow] = []
        for s in biz.sku_metrics:
            sv = SkuVelocityRow(
                sku=s.sku,
                potion_name=s.potion_name,
                units_sold=s.units_sold,
                revenue_gold=s.revenue_gold,
                cogs_gold=s.cogs_gold,
                gross_profit_gold=s.gross_profit_gold,
                gmroi=s.gmroi,
                unit_fill_rate=s.unit_fill_rate,
                stockout_units=s.stockout_units,
                lost_gross_profit_gold=s.lost_gross_profit_gold,
            )
            sku_velocity.append(sv)
            conn.execute(
                """
                INSERT INTO gold_sku_velocity (
                    sku, potion_name, units_sold, revenue_gold, cogs_gold, gross_profit_gold,
                    gmroi, unit_fill_rate, stockout_units, lost_gross_profit_gold
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sv.sku,
                    sv.potion_name,
                    sv.units_sold,
                    sv.revenue_gold,
                    sv.cogs_gold,
                    sv.gross_profit_gold,
                    sv.gmroi,
                    sv.unit_fill_rate,
                    sv.stockout_units,
                    sv.lost_gross_profit_gold,
                ),
            )

        # 5. Gold class telemetry mart.
        class_raw = conn.execute(
            """
            SELECT
                character_class,
                COUNT(*) AS visits,
                SUM(purchased) AS purchases,
                AVG(price_gold) AS avg_price,
                AVG((predicted_buy_prob - purchased) * (predicted_buy_prob - purchased)) AS brier
            FROM silver_visit_features
            GROUP BY character_class
            ORDER BY character_class ASC
            """
        ).fetchall()
        class_telemetry: list[ClassTelemetryRow] = []
        for r in class_raw:
            visits = int(r["visits"])
            purchases = int(r["purchases"])
            ct = ClassTelemetryRow(
                character_class=str(r["character_class"]),
                visits=visits,
                purchases=purchases,
                conversion_rate=round(purchases / visits, 4) if visits > 0 else 0.0,
                avg_price_gold=round(float(r["avg_price"]), 2),
                mean_brier=round(float(r["brier"]), 4),
            )
            class_telemetry.append(ct)
            conn.execute(
                """
                INSERT INTO gold_class_telemetry (
                    character_class, visits, purchases, conversion_rate, avg_price_gold, mean_brier
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ct.character_class,
                    ct.visits,
                    ct.purchases,
                    ct.conversion_rate,
                    ct.avg_price_gold,
                    ct.mean_brier,
                ),
            )

        # Coin-for-coin GL reconciliation check.
        gl_pnl = ledger.income_statement_in_conn(conn)
        reconciles = gold_rev_cp == gl_pnl.revenue_copper and gold_cogs_cp == gl_pnl.cogs_copper

        checksum = compute_gold_checksum(daily_pnl, sku_velocity, class_telemetry)
        last_j = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM journal_entries").fetchone()[0])
        last_v = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM visit_events").fetchone()[0])
        last_d = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM demand_events").fetchone()[0])
        conn.execute(
            """
            INSERT INTO medallion_watermarks (
                singleton, last_journal_id, last_visit_id, last_demand_id,
                bronze_journal_rows, bronze_visit_rows, bronze_demand_rows,
                silver_visit_rows, silver_ledger_rows, quarantined_rows,
                pnl_reconciles_with_gl, gold_sha256
            )
            VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(singleton) DO UPDATE SET
                last_journal_id = excluded.last_journal_id,
                last_visit_id = excluded.last_visit_id,
                last_demand_id = excluded.last_demand_id,
                bronze_journal_rows = excluded.bronze_journal_rows,
                bronze_visit_rows = excluded.bronze_visit_rows,
                bronze_demand_rows = excluded.bronze_demand_rows,
                silver_visit_rows = excluded.silver_visit_rows,
                silver_ledger_rows = excluded.silver_ledger_rows,
                quarantined_rows = excluded.quarantined_rows,
                pnl_reconciles_with_gl = excluded.pnl_reconciles_with_gl,
                gold_sha256 = excluded.gold_sha256
            """,
            (
                last_j,
                last_v,
                last_d,
                bronze_journal,
                len(raw_visits),
                bronze_demand,
                valid_visit_count,
                silver_ledger_count,
                quarantined_count,
                int(reconciles),
                checksum,
            ),
        )

    return MedallionRebuildReport(
        bronze_journal_rows=bronze_journal,
        bronze_visit_rows=len(raw_visits),
        bronze_demand_rows=bronze_demand,
        silver_visit_rows=valid_visit_count,
        silver_ledger_rows=silver_ledger_count,
        quarantined_rows=quarantined_count,
        pnl_reconciles_with_gl=reconciles,
        gold_sha256=checksum,
        daily_pnl=daily_pnl,
        sku_velocity=sku_velocity,
        class_telemetry=class_telemetry,
    )


def read_medallion_summary(ledger: ApothecaryLedger) -> MedallionRebuildReport:
    """Serve persisted Gold marts under a read snapshot when watermarks match, rebuilding only when stale."""
    with ledger.read_conn() as conn:
        has_wm = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'medallion_watermarks'"
        ).fetchone()
        if has_wm is not None:
            wm = conn.execute("SELECT * FROM medallion_watermarks WHERE singleton = 1").fetchone()
            if wm is not None:
                cur_j = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM journal_entries").fetchone()[0])
                cur_v = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM visit_events").fetchone()[0])
                cur_d = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM demand_events").fetchone()[0])
                if (
                    int(wm["last_journal_id"]) == cur_j
                    and int(wm["last_visit_id"]) == cur_v
                    and int(wm["last_demand_id"]) == cur_d
                ):
                    daily_pnl = [
                        DailyPnlRow(
                            day_num=int(r["day_num"]),
                            revenue_gold=float(r["revenue_gold"]),
                            cogs_gold=float(r["cogs_gold"]),
                            gross_profit_gold=float(r["gross_profit_gold"]),
                            capex_gold=float(r["capex_gold"]),
                            net_cash_flow_gold=float(r["net_cash_flow_gold"]),
                        )
                        for r in conn.execute("SELECT * FROM gold_daily_pnl ORDER BY day_num ASC")
                    ]
                    sku_velocity = [
                        SkuVelocityRow(
                            sku=str(r["sku"]),
                            potion_name=str(r["potion_name"]),
                            units_sold=int(r["units_sold"]),
                            revenue_gold=float(r["revenue_gold"]),
                            cogs_gold=float(r["cogs_gold"]),
                            gross_profit_gold=float(r["gross_profit_gold"]),
                            gmroi=float(r["gmroi"]),
                            unit_fill_rate=float(r["unit_fill_rate"]),
                            stockout_units=int(r["stockout_units"]),
                            lost_gross_profit_gold=float(r["lost_gross_profit_gold"]),
                        )
                        for r in conn.execute("SELECT * FROM gold_sku_velocity ORDER BY revenue_gold DESC, sku ASC")
                    ]
                    class_telemetry = [
                        ClassTelemetryRow(
                            character_class=str(r["character_class"]),
                            visits=int(r["visits"]),
                            purchases=int(r["purchases"]),
                            conversion_rate=float(r["conversion_rate"]),
                            avg_price_gold=float(r["avg_price_gold"]),
                            mean_brier=float(r["mean_brier"]),
                        )
                        for r in conn.execute(
                            "SELECT * FROM gold_class_telemetry ORDER BY character_class ASC"
                        )
                    ]
                    return MedallionRebuildReport(
                        bronze_journal_rows=int(wm["bronze_journal_rows"]),
                        bronze_visit_rows=int(wm["bronze_visit_rows"]),
                        bronze_demand_rows=int(wm["bronze_demand_rows"]),
                        silver_visit_rows=int(wm["silver_visit_rows"]),
                        silver_ledger_rows=int(wm["silver_ledger_rows"]),
                        quarantined_rows=int(wm["quarantined_rows"]),
                        pnl_reconciles_with_gl=bool(wm["pnl_reconciles_with_gl"]),
                        gold_sha256=str(wm["gold_sha256"]),
                        daily_pnl=daily_pnl,
                        sku_velocity=sku_velocity,
                        class_telemetry=class_telemetry,
                    )
    return rebuild_analytics(ledger)
