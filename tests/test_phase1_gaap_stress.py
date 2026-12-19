"""TDD tests for Phase 1: GAAP copper ledger, immutability triggers, WAL stress lab, and retail finance."""

import sqlite3
from pathlib import Path

import pytest

from apothecary.analytics import compute_business_metrics
from apothecary.ledger import (
    COPPER_PER_GOLD,
    ApothecaryLedger,
    PotionMix,
)
from apothecary.stress import run_concurrency_suite


def test_gaap_perpetual_inventory_mwac_copper_and_statements(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "gaap.db")
    ledger.register_recipe("REVEL", "Revelry Draft", PotionMix(25, 25, 30, 20), 80)

    # Seed cash is 100g (10,000 cp). Buy 1 small red barrel? Let's test multi-channel blend after extra seed/sale.
    # Start with pure red starter to earn cash, then test exact 4-channel MWAC copper precision.
    ledger.register_recipe("RED", "Crimson Vigor", PotionMix(100, 0, 0, 0), 90)
    ledger.record_barrel_purchase(
        idempotency_key="b-red-1",
        channel="red",
        ml_added=500,
        total_cost=97,  # 9,700 cp / 500 ml = 19.40 cp/ml -> 1,940 cp per 100 ml bottle!
        tick=1,
        virtual_ts_ms=7_200_000,
    )
    ledger.record_bottling(
        idempotency_key="brew-red-1",
        sku="RED",
        quantity=3,  # 300 ml -> exact MWAC = 5,820 cp (1,940 cp per bottle)
        tick=2,
        virtual_ts_ms=14_400_000,
    )

    cart_id = ledger.create_cart(customer_name="Kael", character_class="Fighter", level=8, tick=3)
    ledger.set_cart_item(cart_id=cart_id, sku="RED", quantity=2)
    checkout = ledger.checkout_cart(
        cart_id=cart_id,
        idempotency_key="chk-kael-1",
        payment="gold_pouch",
        tick=3,
        virtual_ts_ms=21_600_000,
    )
    assert checkout.total_gold_paid == 180

    # Exact GAAP statements derived purely from append-only gold_postings.
    pnl = ledger.income_statement()
    assert pnl.revenue_copper == 18_000  # 180g
    assert pnl.cogs_copper == 3_880  # 2 * 1,940 cp exact!
    assert pnl.gross_profit_copper == 14_120
    assert pnl.net_income_copper == 14_120

    bs = ledger.balance_sheet()
    assert bs.cash_copper == (100 - 97 + 180) * COPPER_PER_GOLD
    assert bs.raw_liquid_inventory_copper == 3_880  # 200 ml remaining at 19.40 cp/ml
    assert bs.finished_goods_inventory_copper == 1_940  # 1 bottle remaining at 1,940 cp
    assert bs.storage_equipment_copper == 0
    assert bs.paid_in_capital_copper == 10_000
    assert bs.retained_earnings_copper == 14_120
    assert bs.total_assets_copper == bs.total_equity_copper

    cf = ledger.cash_flow_statement()
    assert cf.operating_cash_flow_direct_copper == (180 - 97) * COPPER_PER_GOLD
    assert cf.operating_cash_flow_direct_copper == cf.operating_cash_flow_indirect_copper
    assert cf.reconciled is True

    inv = ledger.verify_invariants()
    assert inv.ok is True
    assert inv.balance_sheet_balanced is True
    assert inv.subledger_gl_reconciled is True
    assert inv.cash_flow_reconciled is True


def test_append_only_immutability_triggers_block_update_and_delete(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "immutable.db")
    with pytest.raises(sqlite3.IntegrityError, match="append_only_ledger"), ledger.write_tx() as conn:
        conn.execute("UPDATE gold_postings SET amount_copper = 99999")

    with pytest.raises(sqlite3.IntegrityError, match="append_only_ledger"), ledger.write_tx() as conn:
        conn.execute("DELETE FROM journal_entries")


def test_concurrency_stress_suite_proves_immediate_vs_deferred(tmp_path: Path) -> None:
    report = run_concurrency_suite(work_dir=tmp_path, workers=16, compare_sync=True)
    assert report.oversell.succeeded == 10
    assert report.oversell.rejected == 6
    assert report.oversell.final_stock == 0
    assert report.oversell.sqlite_busy_errors == 0
    assert report.oversell.invariants_ok is True

    assert report.overdraft.succeeded == 5
    assert report.overdraft.rejected == report.overdraft.workers - 5
    assert report.overdraft.final_cash_gold == 25
    assert report.overdraft.invariants_ok is True

    assert report.idempotency_storm.fresh_commits == 4
    assert report.idempotency_storm.replayed_commits == 12
    assert report.idempotency_storm.invariants_ok is True

    assert report.mixed_rw.torn_reads == 0
    assert report.mixed_rw.sqlite_busy_snapshot_errors == 0
    assert report.mixed_rw.invariants_ok is True

    # Negative control: BEGIN DEFERRED under concurrent writers experiences lock upgrade conflicts.
    assert report.deferred_control.immediate_busy_snapshot_errors == 0
    assert report.deferred_control.deferred_busy_snapshot_errors > 0
    assert report.sync_comparison is not None
    assert report.sync_comparison.full_p50_ms >= 0.0
    assert report.sync_comparison.normal_p50_ms >= 0.0


def test_retail_finance_analytics_twai_gmroi_dio_and_lost_sales(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "finance.db")
    ledger.register_recipe("RED", "Crimson Vigor", PotionMix(100, 0, 0, 0), 80)
    ledger.record_barrel_purchase(
        idempotency_key="b1",
        channel="red",
        ml_added=500,
        total_cost=100,
        tick=0,
        virtual_ts_ms=0,
    )
    ledger.record_bottling(
        idempotency_key="m1",
        sku="RED",
        quantity=3,
        tick=1,
        virtual_ts_ms=7_200_000,
    )
    cart_id = ledger.create_cart(customer_name="Lyra", character_class="Fighter", level=10, tick=6)
    ledger.set_cart_item(cart_id=cart_id, sku="RED", quantity=2)
    ledger.checkout_cart(
        cart_id=cart_id,
        idempotency_key="c1",
        payment="gold_pouch",
        tick=6,
        virtual_ts_ms=43_200_000,
    )
    # Persist demand events (1 fulfilled order of 2, 1 stockout of 1 bottle).
    ledger.record_demand_event(
        virtual_ts_ms=43_200_000,
        tick=6,
        sku="RED",
        character_class="Fighter",
        qty_demanded=2,
        qty_fulfilled=2,
        unit_price_gold=80,
        est_unit_cost_copper=2_000,
    )
    ledger.record_demand_event(
        virtual_ts_ms=86_400_000,
        tick=12,
        sku="RED",
        character_class="Fighter",
        qty_demanded=1,
        qty_fulfilled=0,
        unit_price_gold=80,
        est_unit_cost_copper=2_000,
    )

    metrics = compute_business_metrics(ledger, end_ts_ms=86_400_000)
    assert metrics.revenue_gold == pytest.approx(160.0)
    assert metrics.cogs_gold == pytest.approx(40.0)
    assert metrics.gross_margin_pct == pytest.approx(75.0)
    assert metrics.twai_total_gold > 0.0
    assert metrics.gmroi > 1.0
    assert metrics.dio_total_days > 0.0
    assert metrics.ccc_days == pytest.approx(metrics.dio_total_days)
    assert metrics.unit_fill_rate == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert metrics.lost_revenue_gold == pytest.approx(80.0)
    assert metrics.lost_gross_profit_gold == pytest.approx(60.0)
