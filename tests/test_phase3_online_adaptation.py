"""Phase 3 TDD tests: seasonal 100 ml preference drift, drift detectors, online policies, and shadow registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apothecary.ledger import ApothecaryLedger, PotionMix, PotionRecipe
from apothecary.ml.drift import (
    ADWINDetector,
    DriftMonitor,
    PageHinkleyDetector,
    compute_psi,
    rolling_ece,
)
from apothecary.ml.online_models import (
    ClassicalGBDTBanditPolicy,
    ClassicalGLMBanditPolicy,
    NeuralContinualBanditPolicy,
    SeasonalOraclePolicy,
    simplex_rbf_features,
)
from apothecary.ml.registry import (
    FEATURE_SCHEMA_HASH,
    ModelRegistry,
    ShadowComparisonTracker,
)
from apothecary.policies import AnalyticsHeuristicPolicy, HeuristicPolicy, ShopPolicy
from apothecary.simulator import ApothecarySimulator
from apothecary.world import (
    ADVENTURER_CLASSES,
    CLASS_ARCHETYPE,
    COLD_START_SIMPLEX_RECIPES,
    SEASONAL_CLASS_PREFERENCES,
    AdventurerVisitor,
    choose_sku_mnl,
    evaluate_offer_seasonal,
    l1_distance,
    seasonal_preference,
)


def test_seasonal_preferences_and_purist_vs_flexible_curves() -> None:
    assert "Warlock" in ADVENTURER_CLASSES
    assert "Bard" not in ADVENTURER_CLASSES
    assert CLASS_ARCHETYPE["Wizard"] == "purist"
    assert CLASS_ARCHETYPE["Cleric"] == "purist"
    assert CLASS_ARCHETYPE["Warlock"] == "purist"
    assert CLASS_ARCHETYPE["Fighter"] == "flexible"
    assert CLASS_ARCHETYPE["Ranger"] == "flexible"
    assert CLASS_ARCHETYPE["Rogue"] == "flexible"

    # Every season 1..4 recipe sums to 100 ml on the 5 ml grid and shifts meaningfully across seasons.
    for season in range(1, 5):
        assert season in SEASONAL_CLASS_PREFERENCES
        for cls in ADVENTURER_CLASSES:
            pref = seasonal_preference(cls, season)
            assert sum(pref) == 100
            assert all(ch >= 0 and ch % 5 == 0 for ch in pref)
            if season > 1:
                prev = seasonal_preference(cls, season - 1)
                shift = l1_distance(prev, pref)
                assert 40 <= shift <= 140

    # Purist cliff: Wizard rejects recipes with L1 > 40 ml even at 1 gold.
    wizard = AdventurerVisitor("Lyra", "Wizard", 10, False, "none")
    s1_wiz = seasonal_preference("Wizard", 1)
    exact_recipe = PotionRecipe("EXACT", "Exact", PotionMix(*s1_wiz), price_gold=70, active=True)
    far_recipe = PotionRecipe("FAR", "Far", PotionMix(100, 0, 0, 0), price_gold=1, active=True)
    assert l1_distance(s1_wiz, (100, 0, 0, 0)) > 40
    ev_exact = evaluate_offer_seasonal(wizard, exact_recipe, season=1, event="calm", class_reputation=0.5)
    ev_far = evaluate_offer_seasonal(wizard, far_recipe, season=1, event="calm", class_reputation=0.5)
    assert ev_exact.buy_probability > 0.5
    assert ev_far.buy_probability == 0.0

    # Flexible inverse distance-price tradeoff: Fighter buys an off-target recipe if discounted enough.
    fighter = AdventurerVisitor("Garrick", "Fighter", 10, False, "none")
    off_expensive = PotionRecipe("OFF_HI", "Off Hi", PotionMix(50, 50, 0, 0), price_gold=110, active=True)
    off_cheap = PotionRecipe("OFF_LO", "Off Lo", PotionMix(50, 50, 0, 0), price_gold=28, active=True)
    p_hi = evaluate_offer_seasonal(fighter, off_expensive, season=1, event="calm", class_reputation=0.5).buy_probability
    p_lo = evaluate_offer_seasonal(fighter, off_cheap, season=1, event="calm", class_reputation=0.5).buy_probability
    assert p_lo > p_hi
    assert p_lo > 0.35

    # MNL selection chooses among stocked offers or outside option cleanly.
    rng = np.random.default_rng(7)
    chosen, _, _ = choose_sku_mnl(
        fighter,
        [off_expensive, off_cheap],
        season=1,
        event="calm",
        class_reputation=0.5,
        rng=rng,
    )
    assert chosen.sku in {"OFF_HI", "OFF_LO"}


def test_drift_detectors_psi_and_ece() -> None:
    ph = PageHinkleyDetector(delta=0.015, threshold=2.2, min_samples=20)
    adwin = ADWINDetector(delta=0.02, max_window=200)
    rng = np.random.default_rng(42)

    # Stationary stream near 0.0 residual should not fire early.
    early_ph = 0
    for _ in range(40):
        val = float(rng.normal(0.0, 0.08))
        if ph.update(val):
            early_ph += 1
        adwin.update(max(0.0, min(1.0, 0.25 + val)))
    assert early_ph == 0

    # Abrupt positive residual jump (+0.55) must trigger both Page-Hinkley and ADWIN.
    ph_fired = False
    adwin_fired = False
    for _ in range(80):
        val = float(rng.normal(0.55, 0.08))
        if ph.update(val):
            ph_fired = True
        if adwin.update(max(0.0, min(1.0, 0.80 + rng.normal(0.0, 0.05)))):
            adwin_fired = True
    assert ph_fired is True
    assert adwin_fired is True

    # PSI near 0 for identical distributions, > 0.25 for shifted distributions.
    base = rng.normal(0.0, 1.0, size=400)
    same = rng.normal(0.0, 1.0, size=400)
    shifted = rng.normal(1.8, 1.0, size=400)
    assert compute_psi(base, same) < 0.12
    assert compute_psi(base, shifted) > 0.25

    # Rolling ECE catches miscalibration cleanly.
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    good_p = np.array([0.9, 0.85, 0.8, 0.9, 0.1, 0.15, 0.2, 0.1], dtype=np.float64)
    bad_p = np.array([0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)
    assert rolling_ece(y, good_p) < 0.2
    assert rolling_ece(y, bad_p) > 0.7

    mon = DriftMonitor()
    mon.record_prediction("Wizard", predicted_prob=0.8, actual_buy=0, price_gold=70.0)
    snap = mon.summary()
    assert snap["total_observations"] == 1


def test_simplex_rbf_and_online_policies_preserve_invariants_across_rotations(tmp_path: Path) -> None:
    feats = simplex_rbf_features(PotionMix(25, 25, 25, 25))
    assert feats.shape == (15,)
    assert np.all((feats >= 0.0) & (feats <= 1.0))

    policies: list[ShopPolicy] = [
        HeuristicPolicy(),
        AnalyticsHeuristicPolicy(),
        ClassicalGLMBanditPolicy(seed=1),
        ClassicalGBDTBanditPolicy(seed=1),
        NeuralContinualBanditPolicy(seed=1, mode="naive"),
        NeuralContinualBanditPolicy(seed=1, mode="plastic"),
        SeasonalOraclePolicy(),
    ]

    for policy in policies:
        ledger = ApothecaryLedger(tmp_path / f"{policy.name}.db", synchronous="NORMAL", reuse_connection=True)
        try:
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=policy,
                seed=3,
                seasonal_drift=True,
                persist_bronze=True,
                initial_recipes=COLD_START_SIMPLEX_RECIPES,
                record_observations=True,
            )
            sim.step_many(60)
            inv = ledger.verify_invariants()
            assert inv.ok, f"{policy.name} violated invariants: {inv}"
            active = ledger.list_recipes(active_only=True)
            assert len(active) <= 6
            # Bronze events persisted when persist_bronze=True.
            with ledger.read_conn() as conn:
                visits = int(conn.execute("SELECT COUNT(*) FROM visit_events").fetchone()[0])
            assert visits > 0
        finally:
            ledger.close()


def test_model_registry_schema_guard_and_shadow_tracker(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")
    manifest = registry.register(
        policy_name="neural_plastic",
        version="1.0.0",
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        hyperparameters={"heads": 5, "l2_init": 1e-3},
        metrics={"ending_gold": 4200.0, "ece": 0.04},
        created_tick=120,
    )
    loaded = registry.load_and_verify(manifest.model_id, expected_schema_hash=FEATURE_SCHEMA_HASH)
    assert loaded.model_id == manifest.model_id

    with pytest.raises(ValueError, match="schema"):
        registry.load_and_verify(manifest.model_id, expected_schema_hash="deadbeef")

    # Shadow tracker runs Champion & Challenger side-by-side without Challenger mutating ledger.
    ledger = ApothecaryLedger(tmp_path / "shadow.db", synchronous="NORMAL", reuse_connection=True)
    try:
        champion = AnalyticsHeuristicPolicy()
        challenger = ClassicalGLMBanditPolicy(seed=5)
        tracker = ShadowComparisonTracker(champion_name=champion.name, challenger_name=challenger.name)
        sim = ApothecarySimulator(
            ledger=ledger,
            policy=champion,
            shadow_policy=challenger,
            shadow_tracker=tracker,
            seed=5,
            seasonal_drift=True,
            initial_recipes=COLD_START_SIMPLEX_RECIPES,
        )
        sim.step_many(36)
        report = tracker.report()
        assert report["ticks_compared"] == 36
        assert report["champion_name"] == "analytics_heuristic"
        assert report["challenger_name"] == "classical_glm_ts"
        assert "promotion_gate" in report
        assert ledger.verify_invariants().ok
    finally:
        ledger.close()
