"""Tests for time-split dataset extraction, classic ML, PyTorch MLP, and learned shop policies."""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from apothecary.ledger import ApothecaryLedger
from apothecary.ml.dataset import (
    TemporalSplit,
    build_temporal_dataset,
    extract_feature_arrays,
)
from apothecary.ml.models import (
    GBDTConversionModel,
    LearnedShopPolicy,
    LinearConversionModel,
    NeuralApothecaryModel,
    brier_score,
    expected_calibration_error,
    newsvendor_pinball_loss,
)
from apothecary.simulator import ApothecarySimulator


def test_temporal_split_enforces_strict_future_season_ordering(tmp_path: Path) -> None:
    split: TemporalSplit = build_temporal_dataset(
        seed=0,
        ticks_per_season_override=120,
        work_dir=tmp_path,
    )
    assert len(split.train) > 50
    assert len(split.val) > 20
    assert len(split.test) > 20
    assert max(obs.tick for obs in split.train) < min(obs.tick for obs in split.val)
    assert max(obs.tick for obs in split.val) < min(obs.tick for obs in split.test)
    assert all(obs.in_stock == 1 for obs in split.train)


def test_linear_gbdt_and_pytorch_mlp_beat_chance_and_drive_valid_policy(tmp_path: Path) -> None:
    split = build_temporal_dataset(seed=3, ticks_per_season_override=160, work_dir=tmp_path)
    x_tr_cat, x_tr_cont, y_tr_buy, y_tr_gold = extract_feature_arrays(split.train)
    x_va_cat, x_va_cont, y_va_buy, y_va_gold = extract_feature_arrays(split.val)
    x_te_cat, x_te_cont, y_te_buy, _ = extract_feature_arrays(split.test)

    linear = LinearConversionModel().fit(x_tr_cat, x_tr_cont, y_tr_buy)
    gbdt = GBDTConversionModel(seed=3).fit(x_tr_cat, x_tr_cont, y_tr_buy)
    neural = NeuralApothecaryModel(seed=3, epochs=12, patience=4).fit(
        x_tr_cat,
        x_tr_cont,
        y_tr_buy,
        y_tr_gold,
        x_va_cat,
        x_va_cont,
        y_va_buy,
        y_va_gold,
    )

    for model in (linear, gbdt, neural):
        probs = model.predict_buy_proba(x_te_cat, x_te_cont)
        assert probs.shape == y_te_buy.shape
        assert float(probs.min()) >= 0.0
        assert float(probs.max()) <= 1.0
        assert float(roc_auc_score(y_te_buy, probs)) > 0.65
        assert 0.0 <= brier_score(y_te_buy, probs) <= 0.30
        assert 0.0 <= expected_calibration_error(y_te_buy, probs) <= 0.30

    # Newsvendor pinball loss penalizes under-prediction more heavily than over-prediction at tau=0.7.
    under_loss = newsvendor_pinball_loss(np.array([10.0]), np.array([8.0]), tau=0.7)
    over_loss = newsvendor_pinball_loss(np.array([10.0]), np.array([12.0]), tau=0.7)
    assert under_loss > over_loss

    # Plug neural predictor into closed-loop simulator and confirm ledger invariants stay 100% green.
    ledger = ApothecaryLedger(tmp_path / "arena.db")
    sim = ApothecarySimulator(
        ledger=ledger,
        policy=LearnedShopPolicy(name="neural_mlp", predictor=neural),
        seed=9,
    )
    sim.step_many(60)
    assert ledger.verify_invariants().ok is True
    assert sim.total_potions_sold > 0
