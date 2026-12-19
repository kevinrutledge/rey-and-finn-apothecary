"""Streaming monitors for concept drift, covariate shift, and calibration (Page-Hinkley, ADWIN, PSI, ECE)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from apothecary.ml.models import expected_calibration_error
from apothecary.world import ADVENTURER_CLASSES, AdventurerClass

__all__ = [
    "ADWINDetector",
    "DriftEvent",
    "DriftMonitor",
    "PageHinkleyDetector",
    "compute_psi",
    "rolling_ece",
]

# Laplace smoothing floor for PSI histogram bins so empty buckets never divide by zero.
PSI_BIN_FLOOR = 1e-6

# Default rolling observation window per monitor for calibration and feature PSI checks.
DEFAULT_MONITOR_WINDOW = 240


@dataclass(frozen=True)
class DriftEvent:
    detector: str
    character_class: str
    tick: int
    statistic: float


class PageHinkleyDetector:
    """One-sided Page-Hinkley test detecting upward shifts in prediction residuals (p_hat - y)."""

    def __init__(
        self,
        *,
        delta: float = 0.015,
        threshold: float = 2.8,
        min_samples: int = 24,
        alpha: float = 0.995,
    ) -> None:
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.alpha = alpha
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.min_cum_sum = 0.0

    def update(self, value: float) -> bool:
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.cum_sum = self.alpha * self.cum_sum + (value - self.mean - self.delta)
        if self.cum_sum < self.min_cum_sum:
            self.min_cum_sum = self.cum_sum
        if self.n >= self.min_samples and (self.cum_sum - self.min_cum_sum) > self.threshold:
            self.reset()
            return True
        return False

    @property
    def statistic(self) -> float:
        return max(0.0, self.cum_sum - self.min_cum_sum)


class ADWINDetector:
    """Adaptive sliding window change detector using a Hoeffding and Bernstein split bound on [0, 1] streams."""

    def __init__(
        self,
        *,
        delta: float = 0.02,
        max_window: int = 220,
        min_subwindow: int = 16,
    ) -> None:
        self.delta = delta
        self.max_window = max_window
        self.min_subwindow = min_subwindow
        self.window: deque[float] = deque(maxlen=max_window)
        self.last_gap = 0.0

    def reset(self) -> None:
        self.window.clear()
        self.last_gap = 0.0

    def update(self, value: float) -> bool:
        clamped = float(min(1.0, max(0.0, value)))
        self.window.append(clamped)
        n = len(self.window)
        if n < 2 * self.min_subwindow:
            return False

        arr = np.fromiter(self.window, dtype=np.float64, count=n)
        prefix = np.cumsum(arr)
        total_sum = float(prefix[-1])
        total_var = float(np.var(arr))
        log_term = math.log(4.0 * n / max(self.delta, 1e-9))

        best_split: int | None = None
        best_gap = 0.0
        # Stride by 4 for O(W/4) real-time speed inside tick loops while preserving split precision.
        for split in range(self.min_subwindow, n - self.min_subwindow + 1, 4):
            n0 = split
            n1 = n - split
            mu0 = float(prefix[split - 1]) / n0
            mu1 = (total_sum - float(prefix[split - 1])) / n1
            gap = abs(mu0 - mu1)
            harmonic_m = (n0 * n1) / float(n)
            eps_cut = math.sqrt((2.0 / harmonic_m) * max(total_var, 0.02) * log_term) + (
                2.0 / (3.0 * harmonic_m)
            ) * log_term
            if gap > eps_cut and gap > best_gap:
                best_gap = gap
                best_split = split

        self.last_gap = best_gap
        if best_split is not None:
            # Drop the older pre-drift prefix W_0 and retain the fresh sub-window W_1.
            for _ in range(best_split):
                self.window.popleft()
            return True
        return False


def compute_psi(
    baseline: NDArray[np.float64] | list[float],
    current: NDArray[np.float64] | list[float],
    *,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and current 1D continuous samples."""
    b_arr = np.asarray(baseline, dtype=np.float64)
    c_arr = np.asarray(current, dtype=np.float64)
    if len(b_arr) < 10 or len(c_arr) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(b_arr, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate flat quantile edges when discrete values cluster.
    unique_edges = np.unique(edges)
    if len(unique_edges) < 3:
        return 0.0

    b_counts, _ = np.histogram(b_arr, bins=unique_edges)
    c_counts, _ = np.histogram(c_arr, bins=unique_edges)
    b_pct = np.maximum(b_counts / max(1, len(b_arr)), PSI_BIN_FLOOR)
    c_pct = np.maximum(c_counts / max(1, len(c_arr)), PSI_BIN_FLOOR)
    return float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct)))


def rolling_ece(
    y_true: NDArray[np.int64] | list[int],
    probs: NDArray[np.float64] | list[float],
    *,
    n_bins: int = 10,
) -> float:
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    if len(y_arr) == 0:
        return 0.0
    return expected_calibration_error(y_arr, p_arr, n_bins=n_bins)


class DriftMonitor:
    """Aggregates Page-Hinkley and ADWIN drift monitors for each class along with rolling ECE, Brier score, and feature PSI."""

    def __init__(self, *, window_size: int = DEFAULT_MONITOR_WINDOW) -> None:
        self.window_size = window_size
        self.ph_by_class: dict[AdventurerClass, PageHinkleyDetector] = {
            cls: PageHinkleyDetector(delta=0.015, threshold=2.6, min_samples=20)
            for cls in ADVENTURER_CLASSES
        }
        self.adwin_by_class: dict[AdventurerClass, ADWINDetector] = {
            cls: ADWINDetector(delta=0.02, max_window=200) for cls in ADVENTURER_CLASSES
        }
        self.probs: deque[float] = deque(maxlen=window_size)
        self.outcomes: deque[int] = deque(maxlen=window_size)
        self.baseline_prices: list[float] = []
        self.recent_prices: deque[float] = deque(maxlen=window_size)
        self.events: deque[DriftEvent] = deque(maxlen=40)
        self.total_observations = 0

    def record_prediction(
        self,
        character_class: AdventurerClass,
        *,
        predicted_prob: float,
        actual_buy: int,
        price_gold: float,
        tick: int = 0,
    ) -> bool:
        self.total_observations += 1
        p = float(min(1.0, max(0.0, predicted_prob)))
        y = 1 if actual_buy > 0 else 0
        residual = p - float(y)
        abs_err = abs(residual)

        self.probs.append(p)
        self.outcomes.append(y)
        if len(self.baseline_prices) < self.window_size:
            self.baseline_prices.append(float(price_gold))
        self.recent_prices.append(float(price_gold))

        fired = False
        if self.ph_by_class[character_class].update(residual):
            self.events.append(
                DriftEvent(
                    detector="page_hinkley",
                    character_class=character_class,
                    tick=tick,
                    statistic=round(abs(residual), 4),
                )
            )
            fired = True
        if self.adwin_by_class[character_class].update(abs_err):
            self.events.append(
                DriftEvent(
                    detector="adwin",
                    character_class=character_class,
                    tick=tick,
                    statistic=round(self.adwin_by_class[character_class].last_gap, 4),
                )
            )
            fired = True
        return fired

    def summary(self, *, current_tick: int | None = None) -> dict[str, Any]:
        y_arr = np.asarray(list(self.outcomes), dtype=np.int64)
        p_arr = np.asarray(list(self.probs), dtype=np.float64)
        brier = float(np.mean((p_arr - y_arr.astype(np.float64)) ** 2)) if len(y_arr) > 0 else 0.0
        ece = rolling_ece(y_arr, p_arr) if len(y_arr) > 0 else 0.0
        psi = compute_psi(self.baseline_prices, list(self.recent_prices))
        recent_events: list[dict[str, Any]] = [
            {
                "detector": ev.detector,
                "character_class": ev.character_class,
                "tick": ev.tick,
                "statistic": ev.statistic,
            }
            for ev in list(self.events)[-10:]
        ]
        ph_stats = {cls: round(det.statistic, 3) for cls, det in self.ph_by_class.items()}
        if len(self.events) > 0 and self.events[-1].tick >= 36:
            if current_tick is not None:
                has_recent_drift = (current_tick - self.events[-1].tick) <= 36
            else:
                has_recent_drift = True
        else:
            has_recent_drift = False
        has_calibration_alert = len(y_arr) >= 40 and ece > 0.14
        status = "drift_alert" if (psi > 0.25 or has_calibration_alert or has_recent_drift) else "stable"
        return {
            "status": status,
            "total_observations": self.total_observations,
            "rolling_brier": round(brier, 4),
            "rolling_ece": round(ece, 4),
            "price_psi": round(psi, 4),
            "ph_statistics": ph_stats,
            "total_drift_events": len(self.events),
            "recent_events": recent_events,
        }
