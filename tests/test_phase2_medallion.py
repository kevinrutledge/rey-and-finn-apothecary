"""TDD tests for Phase 2: Event-sourced SQLite Medallion (Bronze -> Silver -> Gold + Quarantine)."""

from pathlib import Path

from apothecary.ledger import ApothecaryLedger, PotionMix
from apothecary.medallion import rebuild_analytics


def test_medallion_rebuilds_idempotently_reconciles_gold_and_quarantines_bad_bronze(
    tmp_path: Path,
) -> None:
    ledger = ApothecaryLedger(tmp_path / "medallion.db")
    ledger.register_recipe("RED", "Crimson Vigor", PotionMix(100, 0, 0, 0), 80)
    ledger.record_barrel_purchase(
        idempotency_key="m:b1", channel="red", ml_added=500, total_cost=100, tick=0, virtual_ts_ms=0
    )
    ledger.record_bottling(
        idempotency_key="m:brew1", sku="RED", quantity=4, tick=1, virtual_ts_ms=7_200_000
    )
    cid = ledger.create_cart(customer_name="Lyra", character_class="Fighter", level=8, tick=2)
    ledger.set_cart_item(cart_id=cid, sku="RED", quantity=2)
    ledger.checkout_cart(
        cart_id=cid, idempotency_key="m:chk1", payment="gold", tick=2, virtual_ts_ms=14_400_000
    )
    ledger.record_demand_event(
        virtual_ts_ms=14_400_000,
        tick=2,
        sku="RED",
        character_class="Fighter",
        qty_demanded=2,
        qty_fulfilled=2,
        unit_price_gold=80,
        est_unit_cost_copper=2_000,
    )
    # Valid Bronze visit row
    ledger.record_visit_event(
        virtual_ts_ms=14_400_000,
        tick=2,
        season=1,
        week=1,
        day_index=0,
        hour=4,
        event="calm",
        character_class="Fighter",
        level=8,
        sku="RED",
        red=100,
        green=0,
        blue=0,
        dark=0,
        price_gold=80,
        class_reputation=0.55,
        trailing_class_visits=3.0,
        in_stock=1,
        purchased=1,
        gold_paid=160,
        predicted_buy_prob=0.72,
        active_policy_id="heuristic",
    )
    # Inject a corrupted Bronze visit row (channel mix sums to 130 != 100 and negative price).
    ledger.record_visit_event(
        virtual_ts_ms=21_600_000,
        tick=3,
        season=1,
        week=1,
        day_index=0,
        hour=6,
        event="calm",
        character_class="UnknownClass",
        level=8,
        sku="RED",
        red=100,
        green=30,
        blue=0,
        dark=0,
        price_gold=-5,
        class_reputation=1.5,
        trailing_class_visits=1.0,
        in_stock=1,
        purchased=0,
        gold_paid=0,
        predicted_buy_prob=0.5,
        active_policy_id="heuristic",
    )

    rep1 = rebuild_analytics(ledger)
    rep2 = rebuild_analytics(ledger)

    # Bit-exact idempotency across consecutive rebuilds.
    assert rep1.gold_sha256 == rep2.gold_sha256
    assert rep1.bronze_visit_rows == 2
    assert rep1.silver_visit_rows == 1
    assert rep1.quarantined_rows == 1
    assert rep1.pnl_reconciles_with_gl is True
    assert len(rep1.daily_pnl) >= 1
    assert rep1.daily_pnl[0].revenue_gold == 160.0
    assert rep1.daily_pnl[0].cogs_gold == 40.0
    assert len(rep1.sku_velocity) >= 1
    assert rep1.sku_velocity[0].sku == "RED"
    assert len(rep1.class_telemetry) == 1
    assert rep1.class_telemetry[0].character_class == "Fighter"
