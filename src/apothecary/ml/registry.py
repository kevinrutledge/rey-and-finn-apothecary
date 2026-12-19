"""Versioned Model Registry keyed by content hash and shadow comparison tracker for live policies."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from apothecary.ml.drift import DriftMonitor, rolling_ece
from apothecary.policies import AdaptiveShopPolicy, PolicyContext, ShopPolicy, VisitFeedback

__all__ = [
    "FEATURE_SCHEMA_FIELDS",
    "FEATURE_SCHEMA_HASH",
    "ModelManifest",
    "ModelRegistry",
    "ShadowComparisonTracker",
    "ShadowTickRecord",
    "compute_feature_schema_hash",
]

# Canonical ordered feature schema shared by online Classical ML and Neural policies.
FEATURE_SCHEMA_FIELDS: tuple[str, ...] = (
    "character_class",
    "rbf_anchor_0..14",
    "price_norm",
    "level_norm",
    "event_boost",
    "class_reputation",
    "mix_red_norm",
    "mix_green_norm",
    "mix_blue_norm",
    "mix_dark_norm",
)


def compute_feature_schema_hash(fields: tuple[str, ...] = FEATURE_SCHEMA_FIELDS) -> str:
    payload = "|".join(fields).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


FEATURE_SCHEMA_HASH = compute_feature_schema_hash()

# Promotion gate minimums: require enough shadow visits before recommending Challenger promotion.
PROMOTION_MIN_VISITS = 80
PROMOTION_MAX_ECE_REGRESSION = 0.015


@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    policy_name: str
    version: str
    feature_schema_hash: str
    hyperparameters: dict[str, Any]
    metrics: dict[str, float]
    created_tick: int


class ModelRegistry:
    """Versioned model manifest store on disk that checks feature schema hashes on load."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.manifests: dict[str, ModelManifest] = {}
        if self.path.exists():
            self._load_disk()

    def _load_disk(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        for entry in raw.get("models", []):
            manifest = ModelManifest(**entry)
            self.manifests[manifest.model_id] = manifest

    def _save_disk(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"models": [asdict(m) for m in self.manifests.values()]}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def register(
        self,
        *,
        policy_name: str,
        version: str,
        feature_schema_hash: str,
        hyperparameters: dict[str, Any],
        metrics: dict[str, float],
        created_tick: int,
    ) -> ModelManifest:
        content = json.dumps(
            {
                "policy_name": policy_name,
                "version": version,
                "feature_schema_hash": feature_schema_hash,
                "hyperparameters": hyperparameters,
                "created_tick": created_tick,
            },
            sort_keys=True,
        ).encode("utf-8")
        model_id = f"{policy_name}-{hashlib.sha256(content).hexdigest()[:12]}"
        manifest = ModelManifest(
            model_id=model_id,
            policy_name=policy_name,
            version=version,
            feature_schema_hash=feature_schema_hash,
            hyperparameters=dict(hyperparameters),
            metrics={k: float(v) for k, v in metrics.items()},
            created_tick=created_tick,
        )
        self.manifests[model_id] = manifest
        self._save_disk()
        return manifest

    def load_and_verify(self, model_id: str, *, expected_schema_hash: str) -> ModelManifest:
        if model_id not in self.manifests:
            raise KeyError(f"Unknown model_id: {model_id}")
        manifest = self.manifests[model_id]
        if manifest.feature_schema_hash != expected_schema_hash:
            raise ValueError(
                f"Feature schema mismatch for {model_id}: "
                f"expected {expected_schema_hash}, got {manifest.feature_schema_hash}"
            )
        return manifest

    def list_manifests(self) -> list[ModelManifest]:
        return list(self.manifests.values())


@dataclass(frozen=True)
class ShadowTickRecord:
    tick: int
    mean_price_delta_gold: float
    rotation_divergence: int
    champion_brier: float
    challenger_brier: float


class ShadowComparisonTracker:
    """Scores a shadow Challenger alongside the live Champion on identical PolicyContexts."""

    def __init__(
        self,
        *,
        champion_name: str,
        challenger_name: str,
        window_size: int = 300,
    ) -> None:
        self.champion_name = champion_name
        self.challenger_name = challenger_name
        self.ticks_compared = 0
        self.price_deltas: deque[float] = deque(maxlen=window_size)
        self.rotation_divergences: deque[int] = deque(maxlen=window_size)
        self.champion_probs: deque[float] = deque(maxlen=window_size)
        self.challenger_probs: deque[float] = deque(maxlen=window_size)
        self.outcomes: deque[int] = deque(maxlen=window_size)
        self.recent_ticks: deque[ShadowTickRecord] = deque(maxlen=40)
        self.drift_monitor = DriftMonitor(window_size=window_size)

    def compare_decisions(
        self,
        *,
        tick: int,
        ctx: PolicyContext,
        champion_prices: dict[str, int],
        challenger: ShopPolicy,
        champion_rotated: bool,
    ) -> None:
        challenger_prices = challenger.choose_catalog_prices(ctx)
        common_skus = [sku for sku in champion_prices if sku in challenger_prices]
        if common_skus:
            mean_delta = float(
                np.mean([abs(challenger_prices[sku] - champion_prices[sku]) for sku in common_skus])
            )
        else:
            mean_delta = 0.0

        challenger_rotated = False
        if isinstance(challenger, AdaptiveShopPolicy):
            challenger_rotated = len(challenger.choose_recipe_rotation(ctx)) > 0

        rot_div = 1 if champion_rotated != challenger_rotated else 0
        self.ticks_compared += 1
        self.price_deltas.append(mean_delta)
        self.rotation_divergences.append(rot_div)

        ch_b = self._brier(self.champion_probs)
        cl_b = self._brier(self.challenger_probs)
        self.recent_ticks.append(
            ShadowTickRecord(
                tick=tick,
                mean_price_delta_gold=round(mean_delta, 2),
                rotation_divergence=rot_div,
                champion_brier=round(ch_b, 4),
                challenger_brier=round(cl_b, 4),
            )
        )

    def score_observations(
        self,
        *,
        champion: ShopPolicy,
        challenger: ShopPolicy,
        observations: list[VisitFeedback],
    ) -> None:
        for obs in observations:
            p_champ = (
                champion.predict_visit_proba(obs)
                if isinstance(champion, AdaptiveShopPolicy)
                else 0.5
            )
            p_chall = (
                challenger.predict_visit_proba(obs)
                if isinstance(challenger, AdaptiveShopPolicy)
                else 0.5
            )
            y = 1 if obs.purchased else 0
            self.champion_probs.append(float(min(1.0, max(0.0, p_champ))))
            self.challenger_probs.append(float(min(1.0, max(0.0, p_chall))))
            self.outcomes.append(y)
            self.drift_monitor.record_prediction(
                obs.character_class,
                predicted_prob=p_champ,
                actual_buy=y,
                price_gold=float(obs.price_gold),
                tick=obs.tick,
            )

    def _brier(self, probs: deque[float]) -> float:
        if not probs or not self.outcomes:
            return 0.0
        n = min(len(probs), len(self.outcomes))
        p = np.asarray(list(probs)[-n:], dtype=np.float64)
        y = np.asarray(list(self.outcomes)[-n:], dtype=np.float64)
        return float(np.mean((p - y) ** 2))

    def evaluate_promotion_gate(self) -> dict[str, Any]:
        n_obs = len(self.outcomes)
        champ_brier = self._brier(self.champion_probs)
        chall_brier = self._brier(self.challenger_probs)
        y_arr = np.asarray(list(self.outcomes), dtype=np.int64)
        champ_ece = rolling_ece(y_arr, list(self.champion_probs)) if n_obs > 0 else 0.0
        chall_ece = rolling_ece(y_arr, list(self.challenger_probs)) if n_obs > 0 else 0.0

        reasons: list[str] = []
        if n_obs < PROMOTION_MIN_VISITS:
            reasons.append(f"Need {PROMOTION_MIN_VISITS} shadow visits (have {n_obs})")
        if chall_brier >= champ_brier:
            reasons.append(f"Challenger Brier ({chall_brier:.4f}) does not beat Champion ({champ_brier:.4f})")
        if chall_ece > champ_ece + PROMOTION_MAX_ECE_REGRESSION:
            reasons.append(f"Challenger ECE ({chall_ece:.4f}) regresses beyond guard ({champ_ece:.4f})")

        return {
            "can_promote": len(reasons) == 0,
            "observations": n_obs,
            "champion_brier": round(champ_brier, 4),
            "challenger_brier": round(chall_brier, 4),
            "brier_gain": round(champ_brier - chall_brier, 4),
            "champion_ece": round(champ_ece, 4),
            "challenger_ece": round(chall_ece, 4),
            "reasons": reasons if reasons else ["Challenger beats Champion Brier within calibration guard"],
        }

    def report(self, *, current_tick: int | None = None) -> dict[str, Any]:
        mean_price_div = float(np.mean(list(self.price_deltas))) if self.price_deltas else 0.0
        rot_div_rate = float(np.mean(list(self.rotation_divergences))) if self.rotation_divergences else 0.0
        return {
            "champion_name": self.champion_name,
            "challenger_name": self.challenger_name,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "ticks_compared": self.ticks_compared,
            "mean_price_divergence_gold": round(mean_price_div, 2),
            "rotation_divergence_rate": round(rot_div_rate, 3),
            "promotion_gate": self.evaluate_promotion_gate(),
            "drift": self.drift_monitor.summary(current_tick=current_tick),
            "recent_ticks": [asdict(r) for r in list(self.recent_ticks)[-12:]],
        }
