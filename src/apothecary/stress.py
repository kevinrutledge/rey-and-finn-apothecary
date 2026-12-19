"""Multithreaded SQLite WAL concurrency stress harness verifying ACID isolation and lock upgrades."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from apothecary.ledger import (
    ApothecaryLedger,
    InsufficientFundsError,
    InsufficientInventoryError,
    PotionMix,
)

__all__ = [
    "ConcurrencySuiteReport",
    "DeferredControlResult",
    "IdempotencyStormResult",
    "MixedReadWriteResult",
    "OverdraftRaceResult",
    "OversellRaceResult",
    "SyncComparisonResult",
    "run_concurrency_suite",
]


@dataclass(frozen=True)
class LatencyStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    writes_per_sec: float


@dataclass(frozen=True)
class OversellRaceResult:
    workers: int
    initial_stock: int
    succeeded: int
    rejected: int
    final_stock: int
    sqlite_busy_errors: int
    invariants_ok: bool
    latency: LatencyStats


@dataclass(frozen=True)
class OverdraftRaceResult:
    workers: int
    starting_cash_gold: int
    barrel_price_gold: int
    succeeded: int
    rejected: int
    final_cash_gold: int
    sqlite_busy_errors: int
    invariants_ok: bool
    latency: LatencyStats


@dataclass(frozen=True)
class IdempotencyStormResult:
    workers: int
    unique_keys: int
    fresh_commits: int
    replayed_commits: int
    final_stock: int
    sqlite_busy_errors: int
    invariants_ok: bool
    latency: LatencyStats


@dataclass(frozen=True)
class MixedReadWriteResult:
    writer_threads: int
    reader_threads: int
    writes_committed: int
    reads_completed: int
    torn_reads: int
    sqlite_busy_snapshot_errors: int
    invariants_ok: bool
    writer_p95_ms: float
    reader_p95_ms: float


@dataclass(frozen=True)
class DeferredControlResult:
    workers: int
    immediate_busy_snapshot_errors: int
    deferred_busy_snapshot_errors: int


@dataclass(frozen=True)
class SyncComparisonResult:
    writes_per_mode: int
    full_p50_ms: float
    full_p95_ms: float
    full_writes_per_sec: float
    normal_p50_ms: float
    normal_p95_ms: float
    normal_writes_per_sec: float
    wal_frames_before_checkpoint: int
    wal_frames_checkpointed: int


@dataclass(frozen=True)
class ConcurrencySuiteReport:
    oversell: OversellRaceResult
    overdraft: OverdraftRaceResult
    idempotency_storm: IdempotencyStormResult
    mixed_rw: MixedReadWriteResult
    deferred_control: DeferredControlResult
    sync_comparison: SyncComparisonResult | None


def summarize_latency(latencies_ms: list[float], elapsed_s: float, committed: int) -> LatencyStats:
    if not latencies_ms:
        return LatencyStats(0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyStats(
        p50_ms=round(float(np.percentile(arr, 50)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        p99_ms=round(float(np.percentile(arr, 99)), 3),
        max_ms=round(float(np.max(arr)), 3),
        writes_per_sec=round(committed / max(elapsed_s, 1e-6), 1),
    )


def seed_stock_for_test(ledger: ApothecaryLedger, *, sku: str, bottles: int) -> None:
    ledger.register_recipe(sku, "Crimson Draught", PotionMix(100, 0, 0, 0), 60)
    ledger.record_barrel_purchase(
        idempotency_key="seed:b1",
        channel="red",
        ml_added=bottles * 100,
        total_cost=90,
        tick=1,
    )
    ledger.record_bottling(idempotency_key="seed:brew1", sku=sku, quantity=bottles, tick=2)


def run_oversell_race(db_path: Path, workers: int, initial_stock: int = 10) -> OversellRaceResult:
    ledger = ApothecaryLedger(db_path, synchronous="FULL")
    try:
        seed_stock_for_test(ledger, sku="CRIMSON", bottles=initial_stock)
        cart_ids = [
            ledger.create_cart(customer_name=f"Hero_{i}", character_class="Fighter", level=6, tick=3)
            for i in range(workers)
        ]
        for cid in cart_ids:
            ledger.set_cart_item(cart_id=cid, sku="CRIMSON", quantity=1)

        barrier = threading.Barrier(workers)
        latencies: list[float] = []
        lat_lock = threading.Lock()
        counts = {"ok": 0, "rej": 0, "busy": 0}

        def worker(idx: int) -> None:
            barrier.wait(timeout=10.0)
            t0 = time.perf_counter_ns()
            try:
                ledger.checkout_cart(
                    cart_id=cart_ids[idx],
                    idempotency_key=f"oversell:{idx}",
                    payment="gold_pouch",
                    tick=3,
                )
                outcome = "ok"
            except InsufficientInventoryError:
                outcome = "rej"
            except sqlite3.OperationalError:
                outcome = "busy"
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            with lat_lock:
                latencies.append(dt_ms)
                counts[outcome] += 1

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))
        elapsed = time.perf_counter() - t_start

        snap = ledger.snapshot()
        inv = ledger.verify_invariants()
        return OversellRaceResult(
            workers=workers,
            initial_stock=initial_stock,
            succeeded=counts["ok"],
            rejected=counts["rej"],
            final_stock=snap.potion_inventory.get("CRIMSON", 0),
            sqlite_busy_errors=counts["busy"],
            invariants_ok=inv.ok,
            latency=summarize_latency(latencies, elapsed, counts["ok"]),
        )
    finally:
        ledger.close()


def run_overdraft_race(db_path: Path, workers: int = 20) -> OverdraftRaceResult:
    ledger = ApothecaryLedger(db_path, synchronous="FULL")
    try:
        # Earn exactly 400g net so treasury sits at 500g (5 * 95g = 475g -> 25g left).
        ledger.register_recipe("GOLD_BOOST", "Gold Boost", PotionMix(100, 0, 0, 0), 250)
        ledger.record_barrel_purchase(
            idempotency_key="od:b0", channel="red", ml_added=200, total_cost=100, tick=1
        )
        ledger.record_bottling(idempotency_key="od:m0", sku="GOLD_BOOST", quantity=2, tick=2)
        cid = ledger.create_cart(customer_name="Patron", character_class="Wizard", level=10, tick=3)
        ledger.set_cart_item(cart_id=cid, sku="GOLD_BOOST", quantity=2)
        ledger.checkout_cart(cart_id=cid, idempotency_key="od:c0", payment="gold", tick=3)
        assert ledger.snapshot().gold == 500

        barrier = threading.Barrier(workers)
        latencies: list[float] = []
        lat_lock = threading.Lock()
        counts = {"ok": 0, "rej": 0, "busy": 0}

        def worker(idx: int) -> None:
            barrier.wait(timeout=10.0)
            t0 = time.perf_counter_ns()
            try:
                ledger.record_barrel_purchase(
                    idempotency_key=f"overdraft:{idx}",
                    channel="red",
                    ml_added=500,
                    total_cost=95,
                    tick=4,
                )
                outcome = "ok"
            except InsufficientFundsError:
                outcome = "rej"
            except sqlite3.OperationalError:
                outcome = "busy"
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            with lat_lock:
                latencies.append(dt_ms)
                counts[outcome] += 1

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))
        elapsed = time.perf_counter() - t_start

        snap = ledger.snapshot()
        inv = ledger.verify_invariants()
        return OverdraftRaceResult(
            workers=workers,
            starting_cash_gold=500,
            barrel_price_gold=95,
            succeeded=counts["ok"],
            rejected=counts["rej"],
            final_cash_gold=snap.gold,
            sqlite_busy_errors=counts["busy"],
            invariants_ok=inv.ok,
            latency=summarize_latency(latencies, elapsed, counts["ok"]),
        )
    finally:
        ledger.close()


def run_idempotency_storm(db_path: Path, workers: int, unique_keys: int = 4) -> IdempotencyStormResult:
    ledger = ApothecaryLedger(db_path, synchronous="FULL")
    try:
        seed_stock_for_test(ledger, sku="CRIMSON", bottles=20)
        cart_ids = [
            ledger.create_cart(customer_name=f"Storm_{i}", character_class="Rogue", level=5, tick=3)
            for i in range(unique_keys)
        ]
        for cid in cart_ids:
            ledger.set_cart_item(cart_id=cid, sku="CRIMSON", quantity=2)

        barrier = threading.Barrier(workers)
        latencies: list[float] = []
        lat_lock = threading.Lock()
        counts = {"fresh": 0, "replayed": 0, "busy": 0}

        def worker(idx: int) -> None:
            slot = idx % unique_keys
            barrier.wait()
            t0 = time.perf_counter_ns()
            try:
                res = ledger.checkout_cart(
                    cart_id=cart_ids[slot],
                    idempotency_key=f"storm-key:{slot}",
                    payment="gold_pouch",
                    tick=3,
                )
                outcome = "replayed" if res.replayed else "fresh"
            except sqlite3.OperationalError:
                outcome = "busy"
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            with lat_lock:
                latencies.append(dt_ms)
                counts[outcome] += 1

        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))
        elapsed = time.perf_counter() - t_start

        snap = ledger.snapshot()
        inv = ledger.verify_invariants()
        return IdempotencyStormResult(
            workers=workers,
            unique_keys=unique_keys,
            fresh_commits=counts["fresh"],
            replayed_commits=counts["replayed"],
            final_stock=snap.potion_inventory.get("CRIMSON", 0),
            sqlite_busy_errors=counts["busy"],
            invariants_ok=inv.ok,
            latency=summarize_latency(latencies, elapsed, counts["fresh"]),
        )
    finally:
        ledger.close()


def run_mixed_rw(db_path: Path, writers: int = 12, readers: int = 6) -> MixedReadWriteResult:
    ledger = ApothecaryLedger(db_path, synchronous="FULL")
    try:
        seed_stock_for_test(ledger, sku="CRIMSON", bottles=writers)
        cart_ids = [
            ledger.create_cart(customer_name=f"RW_{i}", character_class="Cleric", level=7, tick=3)
            for i in range(writers)
        ]
        for cid in cart_ids:
            ledger.set_cart_item(cart_id=cid, sku="CRIMSON", quantity=1)

        total = writers + readers
        barrier = threading.Barrier(total)
        lock = threading.Lock()
        w_lats: list[float] = []
        r_lats: list[float] = []
        stats = {"writes": 0, "reads": 0, "torn": 0, "snap_err": 0}

        def writer_fn(idx: int) -> None:
            barrier.wait(timeout=10.0)
            t0 = time.perf_counter_ns()
            try:
                ledger.checkout_cart(
                    cart_id=cart_ids[idx],
                    idempotency_key=f"rw:chk:{idx}",
                    payment="gold",
                    tick=3,
                )
                with lock:
                    stats["writes"] += 1
            except sqlite3.OperationalError:
                with lock:
                    stats["snap_err"] += 1
            finally:
                with lock:
                    w_lats.append((time.perf_counter_ns() - t0) / 1e6)

        def reader_fn(_: int) -> None:
            barrier.wait(timeout=10.0)
            for _ in range(4):
                t0 = time.perf_counter_ns()
                bs = ledger.balance_sheet()
                cf = ledger.cash_flow_statement()
                inv_snap = ledger.verify_invariants()
                torn = (
                    bs.total_assets_copper != (bs.total_liabilities_copper + bs.total_equity_copper)
                    or not cf.reconciled
                    or inv_snap.projection_drift
                )
                with lock:
                    stats["reads"] += 1
                    if torn:
                        stats["torn"] += 1
                    r_lats.append((time.perf_counter_ns() - t0) / 1e6)

        with ThreadPoolExecutor(max_workers=total) as pool:
            futs = [pool.submit(writer_fn, i) for i in range(writers)] + [
                pool.submit(reader_fn, j) for j in range(readers)
            ]
            for fut in futs:
                fut.result()

        inv = ledger.verify_invariants()
        w_p95 = round(float(np.percentile(w_lats, 95)), 3) if w_lats else 0.0
        r_p95 = round(float(np.percentile(r_lats, 95)), 3) if r_lats else 0.0
        return MixedReadWriteResult(
            writer_threads=writers,
            reader_threads=readers,
            writes_committed=stats["writes"],
            reads_completed=stats["reads"],
            torn_reads=stats["torn"],
            sqlite_busy_snapshot_errors=stats["snap_err"],
            invariants_ok=inv.ok,
            writer_p95_ms=w_p95,
            reader_p95_ms=r_p95,
        )
    finally:
        ledger.close()


def run_deferred_negative_control(db_path: Path, workers: int = 8) -> DeferredControlResult:
    """Reproduce SQLITE_BUSY_SNAPSHOT when BEGIN DEFERRED upgrades a read snapshot compared with BEGIN IMMEDIATE."""
    # Set up simple WAL ledger DB.
    ledger = ApothecaryLedger(db_path, synchronous="FULL")
    ledger.close()

    def run_mode(begin_sql: str) -> int:
        read_barrier = threading.Barrier(workers)
        err_lock = threading.Lock()
        errors = 0

        def worker(idx: int) -> None:
            nonlocal errors
            conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout = 5000;")
            try:
                conn.execute(begin_sql)
                # Read inside transaction before upgrading to write: DEFERRED holds a shared read snapshot
                # that becomes stale once another writer commits, triggering immediate SQLITE_BUSY_SNAPSHOT!
                conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()
                if begin_sql == "BEGIN DEFERRED;":
                    read_barrier.wait(timeout=10.0)
                conn.execute(
                    """
                    INSERT INTO journal_entries (idempotency_key, entry_type, tick, virtual_ts_ms, description)
                    VALUES (?, 'SEED', 0, 0, 'control probe')
                    """,
                    (f"ctrl:{begin_sql}:{idx}",),
                )
                conn.execute("COMMIT;")
            except sqlite3.OperationalError:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                with err_lock:
                    errors += 1
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))
        return errors

    imm_errs = run_mode("BEGIN IMMEDIATE;")
    def_errs = run_mode("BEGIN DEFERRED;")
    return DeferredControlResult(
        workers=workers,
        immediate_busy_snapshot_errors=imm_errs,
        deferred_busy_snapshot_errors=def_errs,
    )


def run_sync_comparison(work_dir: Path, writes: int = 40) -> SyncComparisonResult:
    def bench_mode(mode: Literal["FULL", "NORMAL"]) -> tuple[float, float, float, int, int]:
        ledger = ApothecaryLedger(work_dir / f"sync_{mode.lower()}.db", synchronous=mode)
        try:
            ledger.register_recipe("RED", "Crimson", PotionMix(100, 0, 0, 0), 60)
            ledger.record_barrel_purchase(
                idempotency_key="s:b0", channel="red", ml_added=writes * 100, total_cost=100, tick=0
            )
            ledger.record_bottling(idempotency_key="s:m0", sku="RED", quantity=writes, tick=0)
            cids = [
                ledger.create_cart(customer_name=f"C{i}", character_class="Fighter", level=5, tick=1)
                for i in range(writes)
            ]
            for cid in cids:
                ledger.set_cart_item(cart_id=cid, sku="RED", quantity=1)

            lats: list[float] = []
            t_start = time.perf_counter()
            for i, cid in enumerate(cids):
                t0 = time.perf_counter_ns()
                ledger.checkout_cart(cart_id=cid, idempotency_key=f"s:c:{i}", payment="gold", tick=1)
                lats.append((time.perf_counter_ns() - t0) / 1e6)
            elapsed = time.perf_counter() - t_start
            _, log_frames, ckpt_frames = ledger.wal_checkpoint_passive()
            arr = np.asarray(lats, dtype=np.float64)
            return (
                round(float(np.percentile(arr, 50)), 3),
                round(float(np.percentile(arr, 95)), 3),
                round(writes / max(elapsed, 1e-6), 1),
                log_frames,
                ckpt_frames,
            )
        finally:
            ledger.close()

    full_p50, full_p95, full_wps, log_frames, ckpt_frames = bench_mode("FULL")
    norm_p50, norm_p95, norm_wps, _, _ = bench_mode("NORMAL")
    return SyncComparisonResult(
        writes_per_mode=writes,
        full_p50_ms=full_p50,
        full_p95_ms=full_p95,
        full_writes_per_sec=full_wps,
        normal_p50_ms=norm_p50,
        normal_p95_ms=norm_p95,
        normal_writes_per_sec=norm_wps,
        wal_frames_before_checkpoint=log_frames,
        wal_frames_checkpointed=ckpt_frames,
    )


def run_concurrency_suite(
    *,
    work_dir: Path | None = None,
    workers: int = 16,
    compare_sync: bool = True,
) -> ConcurrencySuiteReport:
    """Execute all five SQLite WAL concurrency verification scenarios in isolation."""
    safe_workers = max(4, min(24, workers))
    initial_stock = min(10, max(2, safe_workers - 2))
    unique_keys = min(4, max(1, safe_workers // 3))
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        tmp_path = Path(tmp)
        oversell = run_oversell_race(
            tmp_path / "oversell.db", workers=safe_workers, initial_stock=initial_stock
        )
        overdraft = run_overdraft_race(tmp_path / "overdraft.db", workers=max(8, safe_workers))
        storm = run_idempotency_storm(
            tmp_path / "storm.db", workers=safe_workers, unique_keys=unique_keys
        )
        mixed = run_mixed_rw(tmp_path / "mixed.db", writers=min(16, safe_workers), readers=6)
        deferred = run_deferred_negative_control(tmp_path / "deferred.db", workers=min(8, safe_workers))
        sync_cmp = run_sync_comparison(tmp_path, writes=40) if compare_sync else None

    return ConcurrencySuiteReport(
        oversell=oversell,
        overdraft=overdraft,
        idempotency_storm=storm,
        mixed_rw=mixed,
        deferred_control=deferred,
        sync_comparison=sync_cmp,
    )
