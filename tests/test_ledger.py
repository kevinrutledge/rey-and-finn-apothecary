"""Tests for the SQLite WAL append-only double-entry ledger and order search."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from apothecary.ledger import (
    CAPACITY_COST_GOLD,
    INITIAL_GOLD,
    INITIAL_ML_CAPACITY,
    INITIAL_POTION_CAPACITY,
    ApothecaryLedger,
    InsufficientFundsError,
    InsufficientInventoryError,
    LedgerCapacityError,
    PotionMix,
)


def test_ledger_initializes_with_wal_and_balanced_seed(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "shop.db")

    assert ledger.journal_mode() == "wal"
    snap = ledger.snapshot()
    assert snap.gold == INITIAL_GOLD
    assert snap.ml_capacity == INITIAL_ML_CAPACITY
    assert snap.potion_capacity == INITIAL_POTION_CAPACITY
    assert snap.total_ml == 0
    assert snap.total_potions == 0

    report = ledger.verify_invariants()
    assert report.ok is True
    assert report.unbalanced_journal_entries == 0


def test_recipe_validation_and_six_sku_active_catalog_cap(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "shop.db")

    with pytest.raises(ValueError, match="100"):
        ledger.register_recipe("BAD_SUM", "Bad Sum", PotionMix(50, 20, 10, 0), 50)

    with pytest.raises(ValueError, match="SKU"):
        ledger.register_recipe("bad-sku!", "Bad SKU", PotionMix(100, 0, 0, 0), 50)

    for i in range(6):
        ledger.register_recipe(f"POT_{i}", f"Potion {i}", PotionMix(100 - i * 10, i * 10, 0, 0), 50)

    # 7th recipe can be registered inactive, or activating it past 6 must fail.
    with pytest.raises(ValueError, match="at most 6"):
        ledger.register_recipe("POT_6", "Potion 6", PotionMix(0, 0, 100, 0), 50, active=True)


def test_barrel_purchase_and_bottling_enforce_funds_capacity_and_idempotency(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "shop.db")
    ledger.register_recipe("CRIMSON", "Crimson Draught", PotionMix(100, 0, 0, 0), 55)

    # Cannot overspend initial 100 gold.
    with pytest.raises(InsufficientFundsError):
        ledger.record_barrel_purchase(
            idempotency_key="barrel-too-costly",
            channel="red",
            ml_added=500,
            total_cost=150,
            tick=1,
        )

    # Cannot exceed 10,000 ml capacity even if free.
    with pytest.raises(LedgerCapacityError):
        ledger.record_barrel_purchase(
            idempotency_key="barrel-too-big",
            channel="red",
            ml_added=10_500,
            total_cost=50,
            tick=1,
        )

    first = ledger.record_barrel_purchase(
        idempotency_key="barrel-1",
        channel="red",
        ml_added=500,
        total_cost=100,
        tick=1,
    )
    replay = ledger.record_barrel_purchase(
        idempotency_key="barrel-1",
        channel="red",
        ml_added=500,
        total_cost=100,
        tick=1,
    )
    assert first.replayed is False
    assert replay.replayed is True
    assert replay.journal_entry_id == first.journal_entry_id

    snap = ledger.snapshot()
    assert snap.gold == 0
    assert snap.liquid_ml["red"] == 500

    # Cannot bottle more than 500 ml allows.
    with pytest.raises(InsufficientInventoryError):
        ledger.record_bottling(idempotency_key="brew-too-much", sku="CRIMSON", quantity=6, tick=2)

    brew = ledger.record_bottling(idempotency_key="brew-1", sku="CRIMSON", quantity=5, tick=2)
    brew_replay = ledger.record_bottling(idempotency_key="brew-1", sku="CRIMSON", quantity=5, tick=2)
    assert brew.replayed is False
    assert brew_replay.replayed is True

    after_brew = ledger.snapshot()
    assert after_brew.liquid_ml["red"] == 0
    assert after_brew.potion_inventory["CRIMSON"] == 5
    assert ledger.verify_invariants().ok is True


def test_checkout_is_atomic_idempotent_under_concurrent_threads_and_searchable(tmp_path: Path) -> None:
    db_path = tmp_path / "shop.db"
    ledger = ApothecaryLedger(db_path)
    ledger.register_recipe("CRIMSON", "Crimson Draught", PotionMix(100, 0, 0, 0), 60)
    ledger.record_barrel_purchase(
        idempotency_key="b-init",
        channel="red",
        ml_added=300,
        total_cost=90,
        tick=1,
    )
    ledger.record_bottling(idempotency_key="brew-init", sku="CRIMSON", quantity=3, tick=2)

    cart_id = ledger.create_cart(customer_name="Lyra Ironshield", character_class="Fighter", level=7, tick=3)
    ledger.set_cart_item(cart_id=cart_id, sku="CRIMSON", quantity=2)

    def attempt_checkout() -> tuple[bool, int, int]:
        worker_ledger = ApothecaryLedger(db_path)
        res = worker_ledger.checkout_cart(
            cart_id=cart_id,
            idempotency_key="checkout-lyra-1",
            payment="gold_pouch",
            tick=3,
        )
        return (res.replayed, res.total_potions_bought, res.total_gold_paid)

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: attempt_checkout(), range(8)))

    fresh_runs = [item for item in outcomes if item[0] is False]
    assert len(fresh_runs) == 1
    assert all(item[1] == 2 and item[2] == 120 for item in outcomes)

    snap = ledger.snapshot()
    assert snap.gold == 130
    assert snap.potion_inventory["CRIMSON"] == 1
    assert ledger.verify_invariants().ok is True

    # Cannot buy 2 more when only 1 remains.
    cart2 = ledger.create_cart(customer_name="Bram", character_class="Rogue", level=4, tick=4)
    ledger.set_cart_item(cart_id=cart2, sku="CRIMSON", quantity=2)
    with pytest.raises(InsufficientInventoryError):
        ledger.checkout_cart(cart_id=cart2, idempotency_key="checkout-bram", payment="gold", tick=4)

    # Order search filters and sorts cleanly.
    page = ledger.search_orders(customer_name="lyra", sort_col="line_item_total", sort_order="desc")
    assert len(page.results) == 1
    assert page.results[0].customer_name == "Lyra Ironshield"
    assert page.results[0].line_item_total == 120


def test_capacity_upgrade_increases_limits_and_balances_double_entry(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "shop.db")
    ledger.register_recipe("STAR", "Starlight Tonic", PotionMix(0, 0, 100, 0), 250)
    ledger.record_barrel_purchase(idempotency_key="b1", channel="blue", ml_added=500, total_cost=100, tick=1)
    ledger.record_bottling(idempotency_key="m1", sku="STAR", quantity=5, tick=2)

    cart_id = ledger.create_cart(customer_name="Archmage Vey", character_class="Wizard", level=15, tick=3)
    ledger.set_cart_item(cart_id=cart_id, sku="STAR", quantity=5)
    ledger.checkout_cart(cart_id=cart_id, idempotency_key="c1", payment="gold", tick=3)
    assert ledger.snapshot().gold == 1250

    upgrade = ledger.record_capacity_upgrade(
        idempotency_key="cap-1",
        potion_capacity_units=1,
        ml_capacity_units=0,
        tick=12,
    )
    assert upgrade.replayed is False
    snap = ledger.snapshot()
    assert snap.gold == 1250 - CAPACITY_COST_GOLD
    assert snap.potion_capacity == INITIAL_POTION_CAPACITY + 50
    assert ledger.verify_invariants().ok is True


def test_materialized_projections_match_append_only_ledger_and_detect_drift(tmp_path: Path) -> None:
    ledger = ApothecaryLedger(tmp_path / "shop.db")
    ledger.register_recipe("CRIMSON", "Crimson Draught", PotionMix(100, 0, 0, 0), 60)
    ledger.record_barrel_purchase(idempotency_key="b1", channel="red", ml_added=300, total_cost=90, tick=1)
    ledger.record_bottling(idempotency_key="m1", sku="CRIMSON", quantity=2, tick=2)

    report = ledger.verify_invariants()
    assert report.ok is True
    assert report.projection_drift is False

    # Manually corrupt the materialized balance projection to verify verify_invariants() catches drift.
    with ledger.write_tx() as conn:
        conn.execute("UPDATE account_balances SET balance_copper = balance_copper + 99900")

    drifted = ledger.verify_invariants()
    assert drifted.ok is False
    assert drifted.projection_drift is True

    # Reset clears both append-only logs and projections cleanly.
    ledger.reset()
    assert ledger.verify_invariants().ok is True
    assert ledger.snapshot().gold == INITIAL_GOLD
