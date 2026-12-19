"""Season 4 offline evaluation across multiple seeds, Dragon Siege stress test, and closed-loop Gold Arena."""

import json
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from scipy.stats import t
from sklearn.metrics import log_loss, roc_auc_score

from apothecary.analytics import compute_business_metrics
from apothecary.ledger import ApothecaryLedger
from apothecary.ml.dataset import build_temporal_dataset, extract_feature_arrays
from apothecary.ml.models import (
    ConversionPredictor,
    GBDTConversionModel,
    LearnedShopPolicy,
    LinearConversionModel,
    NeuralApothecaryModel,
    brier_score,
    expected_calibration_error,
)
from apothecary.ml.online_models import (
    ClassicalGBDTBanditPolicy,
    ClassicalGLMBanditPolicy,
    NeuralContinualBanditPolicy,
    SeasonalOraclePolicy,
)
from apothecary.policies import (
    AdaptiveShopPolicy,
    AnalyticsHeuristicPolicy,
    HeuristicPolicy,
    ShopPolicy,
    VisitFeedback,
)
from apothecary.simulator import ApothecarySimulator
from apothecary.world import (
    ADVENTURER_CLASSES,
    CLASS_ARCHETYPE,
    COLD_START_SIMPLEX_RECIPES,
    TICKS_PER_SEASON,
    TICKS_PER_WEEK,
    AdventurerClass,
    l1_distance,
    seasonal_preference,
)

__all__ = [
    "DEFAULT_BENCHMARK_SEEDS",
    "ONLINE_SEASON_TICKS",
    "MetricInterval",
    "format_benchmark_markdown",
    "format_online_adaptation_markdown",
    "run_full_benchmark",
    "run_online_adaptation_benchmark",
    "summarize_interval",
    "write_benchmark_artifacts",
    "write_online_adaptation_artifacts",
]

# Five independent deterministic world seeds for 95% t confidence intervals.
DEFAULT_BENCHMARK_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

# Number of ticks for each closed-loop Season 4 evaluation run (one full 12-week season).
ARENA_SEASON_TICKS = TICKS_PER_SEASON

# Four-week seasons (336 ticks/season, 1,344 ticks across 4 seasons) for the online drift race.
ONLINE_SEASON_TICKS = TICKS_PER_WEEK * 4
DISCOVERY_L1_THRESHOLD_ML = 20


@dataclass(frozen=True)
class MetricInterval:
    mean: float
    sd: float
    ci_low: float
    ci_high: float
    n: int


def summarize_interval(values: Sequence[float], *, confidence: float = 0.95) -> MetricInterval:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return MetricInterval(mean=mean, sd=0.0, ci_low=mean, ci_high=mean, n=n)
    sd = float(arr.std(ddof=1))
    alpha = 1.0 - confidence
    t_crit = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))
    half = t_crit * sd / float(np.sqrt(n))
    return MetricInterval(mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half, n=n)


def evaluate_offline_predictions(
    y_true: np.ndarray[Any, np.dtype[np.int64]],
    probs: np.ndarray[Any, np.dtype[np.float64]],
    prices: np.ndarray[Any, np.dtype[np.float32]],
    y_gold: np.ndarray[Any, np.dtype[np.float32]],
) -> dict[str, float]:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    exp_rev = clipped * prices.astype(np.float64)
    rev_rmse = float(np.sqrt(np.mean((exp_rev - y_gold.astype(np.float64)) ** 2)))
    return {
        "roc_auc": float(roc_auc_score(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped)),
        "brier": brier_score(y_true, clipped),
        "ece": expected_calibration_error(y_true, clipped),
        "revenue_rmse": rev_rmse,
    }


def evaluate_closed_loop_arena(
    policy: ShopPolicy,
    *,
    seed: int,
    ticks: int,
    demand_shock_season: int | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        ledger = ApothecaryLedger(
            Path(tmp) / f"arena_{policy.name}_{seed}.db",
            synchronous="NORMAL",
            reuse_connection=True,
        )
        try:
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=policy,
                seed=seed,
                demand_shock_season=demand_shock_season,
                record_observations=False,
            )
            sim.step_many(ticks)
            snap = ledger.snapshot()
            invariants_ok = ledger.verify_invariants().ok
        finally:
            ledger.close()
        total_demand = sim.total_potions_sold + sim.total_stockouts
        fill_rate = float(sim.total_potions_sold / total_demand) if total_demand > 0 else 1.0
        mean_rep = float(np.mean(list(sim.reputation.values())))
        # Book value = cash + wholesale value of remaining liquid + cost basis of stocked potions.
        book_value = float(snap.gold) + 0.18 * snap.total_ml + 20.0 * snap.total_potions
        return {
            "ending_gold": float(snap.gold),
            "book_value_gold": book_value,
            "total_revenue_gold": float(sim.total_revenue_gold),
            "potions_sold": float(sim.total_potions_sold),
            "fill_rate": fill_rate,
            "mean_reputation": mean_rep,
            "invariants_ok": 1.0 if invariants_ok else 0.0,
        }


def aggregate_metrics(records: list[dict[str, float]]) -> dict[str, dict[str, Any]]:
    keys = list(records[0].keys())
    return {k: asdict(summarize_interval([r[k] for r in records])) for k in keys}


def run_full_benchmark(
    *,
    seeds: Sequence[int] = DEFAULT_BENCHMARK_SEEDS,
    ticks_per_season_override: int | None = None,
    neural_epochs: int = 30,
) -> dict[str, Any]:
    arena_ticks = ticks_per_season_override or ARENA_SEASON_TICKS

    offline_standard: dict[str, list[dict[str, float]]] = {
        "prior_baseline": [],
        "linear_logistic": [],
        "classic_gbdt": [],
        "pytorch_mlp": [],
    }
    offline_shock: dict[str, list[dict[str, float]]] = {
        "prior_baseline": [],
        "linear_logistic": [],
        "classic_gbdt": [],
        "pytorch_mlp": [],
    }
    arena_standard: dict[str, list[dict[str, float]]] = {
        "heuristic": [],
        "linear_logistic": [],
        "classic_gbdt": [],
        "pytorch_mlp": [],
    }
    arena_shock: dict[str, list[dict[str, float]]] = {
        "heuristic": [],
        "linear_logistic": [],
        "classic_gbdt": [],
        "pytorch_mlp": [],
    }

    total_train_obs = 0
    total_test_obs = 0

    for seed in seeds:
        print(f"[benchmark] seed {seed}: generating temporal dataset...", flush=True)
        split = build_temporal_dataset(seed=seed, ticks_per_season_override=ticks_per_season_override)
        # Generate shock Season 4 test observations directly (1 season on unseen shock seed).
        shock_split = build_temporal_dataset(
            seed=seed + 500,
            demand_shock_season=4,
            ticks_per_season_override=ticks_per_season_override or 336,
        )
        total_train_obs += len(split.train)
        total_test_obs += len(split.test)

        x_tr_cat, x_tr_cont, y_tr_buy, y_tr_gold = extract_feature_arrays(split.train)
        x_va_cat, x_va_cont, y_va_buy, y_va_gold = extract_feature_arrays(split.val)
        x_te_cat, x_te_cont, y_te_buy, y_te_gold = extract_feature_arrays(split.test)
        x_sh_cat, x_sh_cont, y_sh_buy, y_sh_gold = extract_feature_arrays(shock_split.test)

        prior_rate = float(y_tr_buy.mean())
        prices_te = (x_te_cont[:, 9] * 100.0).astype(np.float32)
        prices_sh = (x_sh_cont[:, 9] * 100.0).astype(np.float32)

        offline_standard["prior_baseline"].append(
            evaluate_offline_predictions(
                y_te_buy,
                np.full(len(y_te_buy), prior_rate, dtype=np.float64),
                prices_te,
                y_te_gold,
            )
        )
        offline_shock["prior_baseline"].append(
            evaluate_offline_predictions(
                y_sh_buy,
                np.full(len(y_sh_buy), prior_rate, dtype=np.float64),
                prices_sh,
                y_sh_gold,
            )
        )

        print(f"[benchmark] seed {seed}: training Linear, HistGBDT, and PyTorch MLP...", flush=True)
        linear = LinearConversionModel().fit(x_tr_cat, x_tr_cont, y_tr_buy)
        gbdt = GBDTConversionModel(seed=seed).fit(x_tr_cat, x_tr_cont, y_tr_buy)
        neural = NeuralApothecaryModel(seed=seed, epochs=neural_epochs).fit(
            x_tr_cat,
            x_tr_cont,
            y_tr_buy,
            y_tr_gold,
            x_va_cat,
            x_va_cont,
            y_va_buy,
            y_va_gold,
        )

        trained: dict[str, ConversionPredictor] = {
            "linear_logistic": linear,
            "classic_gbdt": gbdt,
            "pytorch_mlp": neural,
        }
        for name, model in trained.items():
            offline_standard[name].append(
                evaluate_offline_predictions(
                    y_te_buy,
                    model.predict_buy_proba(x_te_cat, x_te_cont),
                    prices_te,
                    y_te_gold,
                )
            )
            offline_shock[name].append(
                evaluate_offline_predictions(
                    y_sh_buy,
                    model.predict_buy_proba(x_sh_cat, x_sh_cont),
                    prices_sh,
                    y_sh_gold,
                )
            )

        # Closed-loop arena on unseen seed offset (1000 + seed) so evaluation worlds are completely unseen.
        print(f"[benchmark] seed {seed}: running closed-loop Season 4 Gold Arena...", flush=True)
        arena_seed = 1000 + seed
        policies: dict[str, ShopPolicy] = {
            "heuristic": HeuristicPolicy(),
            "linear_logistic": LearnedShopPolicy(name="linear_logistic", predictor=linear),
            "classic_gbdt": LearnedShopPolicy(name="classic_gbdt", predictor=gbdt),
            "pytorch_mlp": LearnedShopPolicy(name="pytorch_mlp", predictor=neural),
        }
        for name, policy in policies.items():
            arena_standard[name].append(
                evaluate_closed_loop_arena(policy, seed=arena_seed, ticks=arena_ticks)
            )
            arena_shock[name].append(
                evaluate_closed_loop_arena(
                    policy,
                    seed=arena_seed,
                    ticks=arena_ticks,
                    demand_shock_season=1,
                )
            )
        print(f"[benchmark] seed {seed}: done.", flush=True)

    return {
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "config": {
            "seeds": list(seeds),
            "season_ticks": arena_ticks,
            "split_protocol": "Train Seasons 1-2, Validate Season 3, Test Held-Out Season 4",
            "avg_train_observations": round(total_train_obs / len(seeds)),
            "avg_test_observations": round(total_test_obs / len(seeds)),
        },
        "offline_standard": {k: aggregate_metrics(v) for k, v in offline_standard.items()},
        "offline_dragon_siege_shock": {k: aggregate_metrics(v) for k, v in offline_shock.items()},
        "closed_loop_arena": {k: aggregate_metrics(v) for k, v in arena_standard.items()},
        "closed_loop_dragon_siege_shock": {k: aggregate_metrics(v) for k, v in arena_shock.items()},
    }


def fmt_ci(entry: dict[str, Any], *, digits: int = 3) -> str:
    return f"{entry['mean']:.{digits}f} ({entry['ci_low']:.{digits}f} to {entry['ci_high']:.{digits}f})"


def fmt_gold(entry: dict[str, Any]) -> str:
    return f"{entry['mean']:,.0f}g ({entry['ci_low']:,.0f}g to {entry['ci_high']:,.0f}g)"


def format_benchmark_markdown(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    ver = payload["versions"]
    lines: list[str] = [
        "# Rey & Finn's Apothecary — Held-Out Season 4 Benchmark Tables",
        "",
        f"NumPy {ver['numpy']}, scikit-learn {ver['scikit_learn']}, PyTorch {ver['torch']}. "
        f"Seeds: {cfg['seeds']} ({cfg['split_protocol']}, avg {cfg['avg_train_observations']:,} train obs, "
        f"{cfg['avg_test_observations']:,} test obs per seed).",
        "",
        "## Offline Conversion & Calibration (Held-Out Season 4, Standard Regime)",
        "",
        "| Model | ROC-AUC (95% t CI) | LogLoss | Brier | ECE | Revenue RMSE (g) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, metrics in payload["offline_standard"].items():
        lines.append(
            f"| {name} | {fmt_ci(metrics['roc_auc'])} | {metrics['log_loss']['mean']:.3f} | "
            f"{metrics['brier']['mean']:.3f} | {metrics['ece']['mean']:.3f} | "
            f"{metrics['revenue_rmse']['mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Offline Distribution-Shift Stress Test (Unseen Season 4 Dragon Siege)",
            "",
            "| Model | ROC-AUC (95% t CI) | LogLoss | Brier | ECE |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for name, metrics in payload["offline_dragon_siege_shock"].items():
        lines.append(
            f"| {name} | {fmt_ci(metrics['roc_auc'])} | {metrics['log_loss']['mean']:.3f} | "
            f"{metrics['brier']['mean']:.3f} | {metrics['ece']['mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Closed-Loop Season 4 Gold Arena (Unseen Worlds, Double-Entry Ledger Verified)",
            "",
            "| Policy | Ending Gold (95% t CI) | Total Revenue | Fill Rate | Mean Reputation | Invariants |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for name, metrics in payload["closed_loop_arena"].items():
        lines.append(
            f"| {name} | {fmt_gold(metrics['ending_gold'])} | {metrics['total_revenue_gold']['mean']:,.0f}g | "
            f"{100.0 * metrics['fill_rate']['mean']:.1f}% | {metrics['mean_reputation']['mean']:.3f} | "
            f"{100.0 * metrics['invariants_ok']['mean']:.0f}% |"
        )

    lines.extend(
        [
            "",
            "## Closed-Loop Dragon Siege Shock Arena",
            "",
            "| Policy | Ending Gold (95% t CI) | Total Revenue | Fill Rate |",
            "| --- | --- | --- | --- |",
        ]
    )
    for name, metrics in payload["closed_loop_dragon_siege_shock"].items():
        lines.append(
            f"| {name} | {fmt_gold(metrics['ending_gold'])} | {metrics['total_revenue_gold']['mean']:,.0f}g | "
            f"{100.0 * metrics['fill_rate']['mean']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def write_benchmark_artifacts(payload: dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "benchmark_tables.md").write_text(
        format_benchmark_markdown(payload),
        encoding="utf-8",
    )


def _catalog_class_l1(
    active_mixes: list[tuple[int, int, int, int]], season: int
) -> dict[AdventurerClass, int]:
    if not active_mixes:
        return dict.fromkeys(ADVENTURER_CLASSES, 200)
    return {
        cls: min(l1_distance(seasonal_preference(cls, season), mix) for mix in active_mixes)
        for cls in ADVENTURER_CLASSES
    }


def evaluate_online_adaptation_policy(
    policy: ShopPolicy,
    *,
    seed: int,
    season_ticks: int = ONLINE_SEASON_TICKS,
    n_seasons: int = 4,
) -> tuple[dict[str, float], list[float]]:
    total_ticks = season_ticks * n_seasons
    with tempfile.TemporaryDirectory() as tmp:
        ledger = ApothecaryLedger(
            Path(tmp) / f"online_{policy.name}_{seed}.db",
            synchronous="NORMAL",
            reuse_connection=True,
        )
        try:
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=policy,
                seed=seed,
                seasonal_drift=True,
                persist_bronze=True,
                initial_recipes=COLD_START_SIMPLEX_RECIPES,
                record_observations=True,
                ticks_per_season=season_ticks,
            )

            weekly_l1: list[float] = []
            all_l1: list[float] = []
            purist_l1: list[float] = []
            flexible_l1: list[float] = []
            s2_s4_l1: list[float] = []

            ttd_by_sc: dict[tuple[int, str], int] = {}
            preq_y: list[int] = []
            preq_p: list[float] = []
            drift_sq_err: list[float] = []
            steady_sq_err: list[float] = []

            prev_obs_idx = 0
            for tick in range(total_ticks):
                res = sim.step()
                season = res.calendar.season
                in_season_tick = tick % season_ticks

                # Score prequential predictions on observations from this tick.
                new_obs = sim.visit_records[prev_obs_idx:]
                prev_obs_idx = len(sim.visit_records)
                for obs in new_obs:
                    fb = VisitFeedback(
                        tick=obs.tick,
                        season=obs.season,
                        day_index=obs.day_index,
                        hour=obs.hour,
                        event=obs.event,
                        character_class=obs.character_class,
                        level=obs.level,
                        sku=obs.sku,
                        mix=(obs.red, obs.green, obs.blue, obs.dark),
                        price_gold=obs.price_gold,
                        class_reputation=obs.class_reputation,
                        in_stock=obs.in_stock > 0,
                        purchased=obs.purchased > 0,
                        gold_paid=obs.gold_paid,
                    )
                    prob = (
                        policy.predict_visit_proba(fb)
                        if isinstance(policy, AdaptiveShopPolicy)
                        else 0.5
                    )
                    prob = float(min(1.0, max(0.0, prob)))
                    y = 1 if obs.purchased > 0 else 0
                    preq_y.append(y)
                    preq_p.append(prob)
                    sq = (prob - float(y)) ** 2
                    if season >= 2 and in_season_tick < 72:
                        drift_sq_err.append(sq)
                    else:
                        steady_sq_err.append(sq)

                active_mixes = [r.mix.as_tuple() for r in ledger.list_recipes(active_only=True)]
                l1_map = _catalog_class_l1(active_mixes, season)
                mean_l1_tick = float(np.mean(list(l1_map.values())))
                all_l1.append(mean_l1_tick)
                if season >= 2:
                    s2_s4_l1.append(mean_l1_tick)
                for cls, dist in l1_map.items():
                    if CLASS_ARCHETYPE[cls] == "purist":
                        purist_l1.append(float(dist))
                    else:
                        flexible_l1.append(float(dist))
                    if dist <= DISCOVERY_L1_THRESHOLD_ML and (season, cls) not in ttd_by_sc:
                        ttd_by_sc[(season, cls)] = in_season_tick

                if (tick + 1) % TICKS_PER_WEEK == 0:
                    weekly_l1.append(mean_l1_tick)

            snap = ledger.snapshot()
            inv_ok = ledger.verify_invariants().ok
            biz = compute_business_metrics(ledger)
            obsolete_rate = sim.total_writeoff_bottles / max(
                1, sim.total_potions_sold + sim.total_writeoff_bottles
            )
        finally:
            ledger.close()

    total_pairs = n_seasons * len(ADVENTURER_CLASSES)
    discovered_pairs = len(ttd_by_sc)
    ttd_values = [
        float(ttd_by_sc.get((s, cls), season_ticks))
        for s in range(1, n_seasons + 1)
        for cls in ADVENTURER_CLASSES
    ]
    purist_ttd = [
        float(ttd_by_sc.get((s, cls), season_ticks))
        for s in range(1, n_seasons + 1)
        for cls in ADVENTURER_CLASSES
        if CLASS_ARCHETYPE[cls] == "purist"
    ]
    flexible_ttd = [
        float(ttd_by_sc.get((s, cls), season_ticks))
        for s in range(1, n_seasons + 1)
        for cls in ADVENTURER_CLASSES
        if CLASS_ARCHETYPE[cls] == "flexible"
    ]

    y_arr = np.asarray(preq_y, dtype=np.int64)
    p_arr = np.asarray(preq_p, dtype=np.float64)
    metrics = {
        "ending_gold": float(snap.gold),
        "total_revenue_gold": float(biz.revenue_gold),
        "gross_profit_gold": float(biz.gross_profit_gold),
        "gmroi": float(biz.gmroi),
        "fill_rate": float(biz.unit_fill_rate),
        "mean_l1_ml": float(np.mean(all_l1)),
        "s2_s4_mean_l1_ml": float(np.mean(s2_s4_l1)) if s2_s4_l1 else float(np.mean(all_l1)),
        "purist_mean_l1_ml": float(np.mean(purist_l1)),
        "flexible_mean_l1_ml": float(np.mean(flexible_l1)),
        "discovery_rate": float(discovered_pairs / total_pairs),
        "time_to_discovery_ticks": float(np.mean(ttd_values)),
        "purist_ttd_ticks": float(np.mean(purist_ttd)),
        "flexible_ttd_ticks": float(np.mean(flexible_ttd)),
        "prequential_brier": brier_score(y_arr, p_arr) if len(y_arr) > 0 else 0.0,
        "prequential_ece": expected_calibration_error(y_arr, p_arr) if len(y_arr) > 0 else 0.0,
        "drift_window_brier": float(np.mean(drift_sq_err)) if drift_sq_err else 0.0,
        "steady_brier": float(np.mean(steady_sq_err)) if steady_sq_err else 0.0,
        "obsolete_stock_rate": float(obsolete_rate),
        "rotations": float(sim.total_rotations),
        "invariants_ok": 1.0 if inv_ok else 0.0,
    }
    return metrics, weekly_l1


def run_online_adaptation_benchmark(
    *,
    seeds: Sequence[int] = DEFAULT_BENCHMARK_SEEDS,
    season_ticks: int = ONLINE_SEASON_TICKS,
    n_seasons: int = 4,
) -> dict[str, Any]:
    policy_names = [
        "static_heuristic",
        "analytics_heuristic",
        "classical_glm_ts",
        "classical_gbdt_ucb",
        "neural_naive",
        "neural_plastic",
        "seasonal_oracle",
    ]
    records: dict[str, list[dict[str, float]]] = {name: [] for name in policy_names}
    weekly_curves: dict[str, list[list[float]]] = {name: [] for name in policy_names}

    for seed in seeds:
        print(f"[online-race] seed {seed}: running 7 policies x {n_seasons} seasons...", flush=True)
        policy_map: dict[str, ShopPolicy] = {
            "static_heuristic": HeuristicPolicy(),
            "analytics_heuristic": AnalyticsHeuristicPolicy(),
            "classical_glm_ts": ClassicalGLMBanditPolicy(seed=seed),
            "classical_gbdt_ucb": ClassicalGBDTBanditPolicy(seed=seed),
            "neural_naive": NeuralContinualBanditPolicy(seed=seed, mode="naive"),
            "neural_plastic": NeuralContinualBanditPolicy(seed=seed, mode="plastic"),
            "seasonal_oracle": SeasonalOraclePolicy(),
        }
        for name, policy in policy_map.items():
            metrics, curve = evaluate_online_adaptation_policy(
                policy,
                seed=2000 + seed,
                season_ticks=season_ticks,
                n_seasons=n_seasons,
            )
            records[name].append(metrics)
            weekly_curves[name].append(curve)
        print(f"[online-race] seed {seed}: done.", flush=True)

    summary = {name: aggregate_metrics(vals) for name, vals in records.items()}
    mean_curves = {
        name: [round(float(x), 2) for x in np.mean(np.asarray(curves, dtype=np.float64), axis=0)]
        for name, curves in weekly_curves.items()
    }
    oracle_gold = summary["seasonal_oracle"]["ending_gold"]["mean"]
    for name in policy_names:
        summary[name]["oracle_gold_capture_pct"] = {
            "mean": round(100.0 * summary[name]["ending_gold"]["mean"] / max(1.0, oracle_gold), 2),
            "sd": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n": len(seeds),
        }

    plasticity_ablation = {
        "neural_plastic_s2_s4_l1_ml": round(summary["neural_plastic"]["s2_s4_mean_l1_ml"]["mean"], 2),
        "neural_naive_s2_s4_l1_ml": round(summary["neural_naive"]["s2_s4_mean_l1_ml"]["mean"], 2),
        "l1_improvement_ml": round(
            summary["neural_naive"]["s2_s4_mean_l1_ml"]["mean"]
            - summary["neural_plastic"]["s2_s4_mean_l1_ml"]["mean"],
            2,
        ),
        "gold_gain": round(
            summary["neural_plastic"]["ending_gold"]["mean"]
            - summary["neural_naive"]["ending_gold"]["mean"],
            1,
        ),
    }

    return {
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "config": {
            "seeds": list(seeds),
            "season_ticks": season_ticks,
            "n_seasons": n_seasons,
            "total_ticks": season_ticks * n_seasons,
            "discovery_l1_threshold_ml": DISCOVERY_L1_THRESHOLD_ML,
            "starting_gold": 100,
            "max_active_skus": 6,
            "protocol": "Cold-start 6-SKU simplex catalog, 4-season non-stationary drift, Purists vs. Flexibles",
        },
        "policies": summary,
        "weekly_l1_curves": mean_curves,
        "plasticity_ablation": plasticity_ablation,
    }


def format_online_adaptation_markdown(payload: dict[str, Any]) -> str:
    cfg = payload["config"]
    ver = payload["versions"]
    lines: list[str] = [
        "# Rey & Finn's Apothecary — 4-Season Online Adaptation Race",
        "",
        f"NumPy {ver['numpy']}, scikit-learn {ver['scikit_learn']}, PyTorch {ver['torch']}. "
        f"Seeds: {cfg['seeds']} ({cfg['n_seasons']} seasons x {cfg['season_ticks']} ticks = "
        f"{cfg['total_ticks']} ticks, starting gold {cfg['starting_gold']}g, 6-SKU cap).",
        "",
        "## Online Preference Discovery & Retail Performance (95% t CI)",
        "",
        "| Policy | Ending Gold (95% t CI) | Mean L1 (ml) | Purist L1 | Flex L1 | Discovery % | TTD (ticks) | GMROI | Brier | ECE | Invariants |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in payload["policies"].items():
        lines.append(
            f"| {name} | {fmt_gold(m['ending_gold'])} | {m['mean_l1_ml']['mean']:.1f} | "
            f"{m['purist_mean_l1_ml']['mean']:.1f} | {m['flexible_mean_l1_ml']['mean']:.1f} | "
            f"{100.0 * m['discovery_rate']['mean']:.1f}% | {m['time_to_discovery_ticks']['mean']:.0f} | "
            f"{m['gmroi']['mean']:.2f}x | {m['prequential_brier']['mean']:.3f} | "
            f"{m['prequential_ece']['mean']:.3f} | {100.0 * m['invariants_ok']['mean']:.0f}% |"
        )
    abl = payload["plasticity_ablation"]
    lines.extend(
        [
            "",
            "## Neural Plasticity Ablation (Seasons 2-4 After Regime Shifts)",
            "",
            f"- `neural_plastic` S2-S4 mean L1: **{abl['neural_plastic_s2_s4_l1_ml']:.2f} ml** "
            f"vs. `neural_naive`: **{abl['neural_naive_s2_s4_l1_ml']:.2f} ml** "
            f"(improvement: **{abl['l1_improvement_ml']:+.2f} ml**, ending gold delta: **{abl['gold_gain']:+,.1f}g**).",
            "",
        ]
    )
    return "\n".join(lines)


def write_online_adaptation_artifacts(payload: dict[str, Any], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "online_adaptation_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "online_adaptation_tables.md").write_text(
        format_online_adaptation_markdown(payload),
        encoding="utf-8",
    )
