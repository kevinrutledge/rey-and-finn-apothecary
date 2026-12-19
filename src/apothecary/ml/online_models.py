"""Online preference discovery policies under seasonal drift, comparing Classical ML (GLM-TS, Monotonic GBDT-UCB) and continual neural bandits."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import Tensor, nn

from apothecary.ledger import CAPACITY_COST_GOLD, CHANNELS, Channel, PotionMix, PotionRecipe
from apothecary.ml.drift import ADWINDetector, PageHinkleyDetector
from apothecary.policies import (
    SIMPLEX_PROBE_LATTICE,
    BarrelOrder,
    BrewOrder,
    CapacityOrder,
    PolicyContext,
    RecipeRotation,
    VisitFeedback,
    snap_mix_to_5ml,
)
from apothecary.world import (
    ADVENTURER_CLASSES,
    EVENT_CLASS_BOOST,
    AdventurerClass,
    BarrelOffer,
    l1_distance,
    seasonal_preference,
)

__all__ = [
    "CANDIDATE_SIMPLEX_POOL",
    "SIMPLEX_RBF_ANCHORS",
    "ClassicalGBDTBanditPolicy",
    "ClassicalGLMBanditPolicy",
    "NeuralContinualBanditPolicy",
    "SeasonalOraclePolicy",
    "SharedInventoryController",
    "simplex_rbf_features",
]

# 15 barycentric simplex anchors (4 vertices, 6 edge midpoints, 4 face centroids, 1 center).
SIMPLEX_RBF_ANCHORS: tuple[tuple[int, int, int, int], ...] = (
    (100, 0, 0, 0),
    (0, 100, 0, 0),
    (0, 0, 100, 0),
    (0, 0, 0, 100),
    (50, 50, 0, 0),
    (50, 0, 50, 0),
    (50, 0, 0, 50),
    (0, 50, 50, 0),
    (0, 50, 0, 50),
    (0, 0, 50, 50),
    (35, 35, 30, 0),
    (35, 35, 0, 30),
    (35, 0, 35, 30),
    (0, 35, 35, 30),
    (25, 25, 25, 25),
)

# L1 RBF bandwidth in ml chosen to overlap smoothly across adjacent barycentric anchors.
RBF_SIGMA_ML = 55.0

# Wholesale liquid unit cost baseline in gold for expected gross margin calculations.
ESTIMATED_UNIT_COST_GOLD = 18.0

# Price search grid shared across Classical ML, Neural, and Oracle policies.
ONLINE_PRICE_GRID: tuple[int, ...] = (36, 44, 52, 60, 68, 76, 86, 98, 112, 128)

CLASS_TO_INDEX: dict[AdventurerClass, int] = {cls: i for i, cls in enumerate(ADVENTURER_CLASSES)}


def _build_candidate_simplex_pool() -> tuple[tuple[int, int, int, int], ...]:
    """Generate a uniform 20 ml simplex grid combined with a barycentric probe lattice of 27 points."""
    seen: set[tuple[int, int, int, int]] = set(SIMPLEX_PROBE_LATTICE)
    for r in range(0, 101, 20):
        for g in range(0, 101 - r, 20):
            for b in range(0, 101 - r - g, 20):
                d = 100 - r - g - b
                seen.add((r, g, b, d))
    return tuple(sorted(seen))


CANDIDATE_SIMPLEX_POOL: tuple[tuple[int, int, int, int], ...] = _build_candidate_simplex_pool()
ANCHOR_MATRIX: NDArray[np.float64] = np.asarray(SIMPLEX_RBF_ANCHORS, dtype=np.float64)


def simplex_rbf_features(mix: PotionMix | tuple[int, int, int, int]) -> NDArray[np.float64]:
    """Compute the 15 barycentric L1-RBF similarity features for a 100 ml potion mix."""
    vec = np.asarray(mix.as_tuple() if isinstance(mix, PotionMix) else mix, dtype=np.float64)
    dists = np.sum(np.abs(ANCHOR_MATRIX - vec[None, :]), axis=1)
    return np.asarray(np.exp(-dists / RBF_SIGMA_ML), dtype=np.float64)


def local_5ml_neighbors(center: tuple[int, int, int, int], step: int = 10) -> list[tuple[int, int, int, int]]:
    """Generate 12 valid simplex neighbors obtained by transferring step ml between two channels."""
    neighbors: list[tuple[int, int, int, int]] = [center]
    for src in range(4):
        if center[src] < step:
            continue
        for dst in range(4):
            if src == dst:
                continue
            cand = list(center)
            cand[src] -= step
            cand[dst] += step
            neighbors.append((cand[0], cand[1], cand[2], cand[3]))
    return neighbors


class SharedInventoryController:
    """Common (s, S) Newsvendor bottling, BOM MRP barrel orders, and capacity expansion backbone.

    Shared by Classical ML, Neural, and Oracle policies so benchmark differences isolate preference
    discovery, calibration, and pricing rather than inventory plumbing.
    """

    def __init__(self) -> None:
        self.sku_sales: dict[str, deque[int]] = {}
        self.sku_last_sale_tick: dict[str, int] = {}
        self.sku_margin_ewma: dict[str, float] = {}
        self.pending_retire_sku: str | None = None
        self.pending_retire_since: int = -1

    def ready_to_retire(self, outgoing_sku: str, ctx: PolicyContext) -> bool:
        """Halt brewing and apply clearance markdowns before retiring a SKU and writing off leftover stock."""
        tick = ctx.calendar.tick
        if tick < 24 or (ctx.snapshot.gold < 260 and ctx.snapshot.total_ml < 1_000):
            return False
        on_hand = ctx.snapshot.potion_inventory.get(outgoing_sku, 0)
        if on_hand <= 2:
            self.pending_retire_sku = None
            return True
        if self.pending_retire_sku != outgoing_sku:
            self.pending_retire_sku = outgoing_sku
            self.pending_retire_since = tick
            return False
        if tick - self.pending_retire_since < 12:
            return False
        self.pending_retire_sku = None
        return True

    def observe(self, observations: list[VisitFeedback]) -> None:
        sold_counts: dict[str, int] = {}
        for obs in observations:
            if obs.purchased:
                sold_counts[obs.sku] = sold_counts.get(obs.sku, 0) + 1
                self.sku_last_sale_tick[obs.sku] = obs.tick
                margin = max(2.0, float(obs.gold_paid) - ESTIMATED_UNIT_COST_GOLD)
                prev = self.sku_margin_ewma.get(obs.sku, 35.0)
                self.sku_margin_ewma[obs.sku] = 0.25 * margin + 0.75 * prev
        for sku in set(list(self.sku_sales.keys()) + list(sold_counts.keys())):
            hist = self.sku_sales.setdefault(sku, deque(maxlen=24))
            hist.append(sold_counts.get(sku, 0))

    def clearance_price(self, recipe: PotionRecipe, *, tick: int, on_hand: int, base_price: int) -> int:
        if on_hand <= 0:
            return base_price
        if recipe.sku == self.pending_retire_sku:
            return 24
        stale = tick - self.sku_last_sale_tick.get(recipe.sku, 0)
        if stale >= 36:
            return max(24, round(base_price * 0.72))
        return base_price

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        remaining_gold = ctx.snapshot.gold
        remaining_ml = ctx.snapshot.ml_capacity - ctx.snapshot.total_ml
        if remaining_gold < 85 or remaining_ml < 500:
            return []

        active = [r for r in ctx.recipes if r.active]
        channel_need: dict[Channel, float] = dict.fromkeys(CHANNELS, 120.0)
        for recipe in active:
            hist = self.sku_sales.get(recipe.sku)
            vel = (sum(hist) / max(1, len(hist))) if hist else 0.5
            weight = max(0.4, vel + 0.4)
            mix = recipe.mix.as_dict()
            for ch in CHANNELS:
                channel_need[ch] += mix[ch] * weight * 8.5

        channel_order = sorted(
            CHANNELS,
            key=lambda ch: ctx.snapshot.liquid_ml[ch] / max(1.0, channel_need[ch]),
        )
        orders: list[BarrelOrder] = []
        for ch in channel_order:
            if ctx.snapshot.liquid_ml[ch] >= channel_need[ch] * 1.45 and ctx.snapshot.total_ml > 2_000:
                continue
            candidates = [
                o
                for o in offers
                if o.channel == ch and o.price_gold <= remaining_gold and o.ml_per_barrel <= remaining_ml
            ]
            if not candidates:
                continue
            best = max(candidates, key=lambda o: o.ml_per_barrel / o.price_gold)
            max_by_gold = remaining_gold // best.price_gold
            max_by_ml = remaining_ml // best.ml_per_barrel
            qty = min(best.quantity_available, max_by_gold, max_by_ml, 2)
            if qty > 0:
                orders.append(BarrelOrder(offer=best, quantity=qty))
                remaining_gold -= qty * best.price_gold
                remaining_ml -= qty * best.ml_per_barrel
        return orders

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        active = [r for r in ctx.recipes if r.active]
        if not active:
            return []
        free_slots = ctx.snapshot.potion_capacity - ctx.snapshot.total_potions
        if free_slots <= 0:
            return []

        # Demand-driven Newsvendor (s, S): size each SKU to 8 ticks of trailing velocity + safety stock.
        targets: dict[str, int] = {}
        for recipe in active:
            if recipe.sku == self.pending_retire_sku:
                targets[recipe.sku] = 0
                continue
            hist = self.sku_sales.get(recipe.sku)
            vel = (sum(hist) / max(1, len(hist))) if hist else 0.45
            safety = 3 if vel >= 0.25 else 2
            targets[recipe.sku] = min(30, max(3, round(vel * 8.0 + safety)))

        total_target = sum(targets.values())
        if total_target > ctx.snapshot.potion_capacity:
            scale = ctx.snapshot.potion_capacity / float(total_target)
            targets = {sku: max(2, int(qty * scale)) if qty > 0 else 0 for sku, qty in targets.items()}

        available_ml: dict[Channel, int] = dict(ctx.snapshot.liquid_ml)
        stock = {r.sku: ctx.snapshot.potion_inventory.get(r.sku, 0) for r in active}
        planned: dict[str, int] = {r.sku: 0 for r in active}

        while free_slots > 0:
            deficits = [r for r in active if stock[r.sku] + planned[r.sku] < targets[r.sku]]
            if not deficits:
                break
            deficits.sort(
                key=lambda r: (targets[r.sku] - (stock[r.sku] + planned[r.sku])) / max(1, targets[r.sku]),
                reverse=True,
            )
            progressed = False
            for recipe in deficits:
                mix = recipe.mix.as_dict()
                if all(available_ml[ch] >= mix[ch] for ch in CHANNELS):
                    for ch in CHANNELS:
                        available_ml[ch] -= mix[ch]
                    planned[recipe.sku] += 1
                    free_slots -= 1
                    progressed = True
                    if free_slots == 0:
                        break
            if not progressed:
                break

        return [BrewOrder(sku=sku, quantity=qty) for sku, qty in planned.items() if qty > 0]

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        if ctx.snapshot.gold < 1_750:
            return CapacityOrder(potion_units=0, ml_units=0)
        # Only expand capacity when demand-driven Newsvendor targets approach current shelf limits.
        active = [r for r in ctx.recipes if r.active]
        demand_target = 0
        for recipe in active:
            hist = self.sku_sales.get(recipe.sku)
            vel = (sum(hist) / max(1, len(hist))) if hist else 0.45
            demand_target += min(30, max(3, round(vel * 8.0 + 3)))
        if demand_target >= int(ctx.snapshot.potion_capacity * 0.85) and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 1_200:
            return CapacityOrder(potion_units=1, ml_units=0)
        return CapacityOrder(potion_units=0, ml_units=0)


class SeasonalOraclePolicy:
    """Oracle upper bound that stocks the true seasonal recipes and sets prices to maximize expected margin."""

    name = "seasonal_oracle"

    def __init__(self) -> None:
        self.inventory = SharedInventoryController()
        self.rotation_counter = 0

    def predict_visit_proba(self, obs: VisitFeedback) -> float:
        pref = seasonal_preference(obs.character_class, obs.season)
        dist = l1_distance(pref, obs.mix)
        match = max(0.0, 1.0 - dist / 120.0)
        logit = (40.0 + 48.0 * match - float(obs.price_gold)) / 12.0
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))

    def observe_tick(self, observations: list[VisitFeedback]) -> None:
        self.inventory.observe(observations)

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]:
        season = ctx.calendar.season
        targets = [seasonal_preference(cls, season) for cls in ADVENTURER_CLASSES]
        active = [r for r in ctx.recipes if r.active]
        active_mixes = [r.mix.as_tuple() for r in active]

        rotations: list[RecipeRotation] = []
        missing = [
            (cls, pref)
            for cls, pref in zip(ADVENTURER_CLASSES, targets, strict=True)
            if pref not in active_mixes
        ]
        if not missing:
            return []

        unused = [r for r in active if r.mix.as_tuple() not in targets]
        for (cls, pref), outgoing in zip(missing, unused, strict=False):
            self.rotation_counter += 1
            rotations.append(
                RecipeRotation(
                    retire_sku=outgoing.sku,
                    new_recipe=PotionRecipe(
                        sku=f"ORA_{cls[:3].upper()}_S{season}_{self.rotation_counter:02d}",
                        name=f"{cls} S{season} Ideal",
                        mix=PotionMix(*pref),
                        price_gold=76,
                        active=True,
                    ),
                )
            )
        return rotations

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        season = ctx.calendar.season
        prices: dict[str, int] = {}
        for recipe in ctx.recipes:
            if not recipe.active:
                continue
            # Identify the closest matching class for this recipe and price near its optimal margin point.
            best_cls = min(
                ADVENTURER_CLASSES,
                key=lambda c: l1_distance(seasonal_preference(c, season), recipe.mix.as_tuple()),
            )
            boost = EVENT_CLASS_BOOST[ctx.event].get(best_cls, 1.0)
            rep = ctx.reputation.get(best_cls, 0.5)
            base = 66.0 + 18.0 * (boost - 1.0) + 10.0 * (rep - 0.5)
            prices[recipe.sku] = max(44, min(116, round(base)))
        return prices

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        return self.inventory.choose_barrels(ctx, offers)

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        return self.inventory.choose_bottling(ctx)

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        return self.inventory.choose_capacity_upgrade(ctx)


def _glm_feature_vector(
    mix: tuple[int, int, int, int],
    price_gold: float,
    level: float,
    event_boost: float,
    class_rep: float,
) -> NDArray[np.float64]:
    rbf = simplex_rbf_features(mix)
    return np.concatenate(
        [
            np.array([1.0], dtype=np.float64),
            rbf,
            np.array(
                [
                    (price_gold - 65.0) / 35.0,
                    (level - 8.0) / 10.0,
                    event_boost - 1.0,
                    class_rep - 0.5,
                ],
                dtype=np.float64,
            ),
        ]
    )


def _select_marginal_retire_sku(
    active: list[PotionRecipe],
    score_matrix: dict[str, dict[AdventurerClass, float]],
) -> PotionRecipe:
    """Retire the active SKU with the smallest submodular marginal contribution across all six classes."""

    def portfolio_value(subset: list[PotionRecipe]) -> float:
        if not subset:
            return 0.0
        return sum(max(score_matrix[r.sku][c] for r in subset) for c in ADVENTURER_CLASSES)

    full_val = portfolio_value(active)
    return min(
        active,
        key=lambda r: full_val - portfolio_value([other for other in active if other.sku != r.sku]),
    )


class ClassicalGLMBanditPolicy:
    """Discounted Laplace logistic bandit for each class over 15 barycentric L1-RBF simplex anchors.

    Combines exponential forgetting, Page-Hinkley drift resets, and Thompson Sampling over
    posterior covariance to locate interior 100 ml blends and Purist tolerance cliffs.
    """

    name = "classical_glm_ts"

    def __init__(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed * 997 + 17)
        self.inventory = SharedInventoryController()
        self.dim = 20
        self.gamma = 0.990
        self.prior_prec = 0.8

        # Per-class MAP mean vector and diagonal Laplace precision (fast, numerically stable, O(d)).
        self.mu: dict[AdventurerClass, NDArray[np.float64]] = {}
        self.prec: dict[AdventurerClass, NDArray[np.float64]] = {}
        self.ph: dict[AdventurerClass, PageHinkleyDetector] = {}
        self.class_obs_count: dict[AdventurerClass, int] = dict.fromkeys(ADVENTURER_CLASSES, 0)
        self.class_recent_buys: dict[AdventurerClass, deque[int]] = {
            cls: deque(maxlen=24) for cls in ADVENTURER_CLASSES
        }
        self.class_best_buy_mix: dict[AdventurerClass, tuple[int, int, int, int] | None] = dict.fromkeys(
            ADVENTURER_CLASSES, None
        )
        self.class_drift_pending: dict[AdventurerClass, bool] = dict.fromkeys(ADVENTURER_CLASSES, False)
        for cls in ADVENTURER_CLASSES:
            w0 = np.zeros(self.dim, dtype=np.float64)
            w0[16] = -1.25  # Informed negative prior on price elasticity.
            self.mu[cls] = w0
            self.prec[cls] = np.full(self.dim, self.prior_prec, dtype=np.float64)
            self.ph[cls] = PageHinkleyDetector(delta=0.015, threshold=2.4, min_samples=18)

        self.rotation_counter = 0
        self.last_rotation_tick = -18
        self.drift_events = 0

    def _predict_raw(self, cls: AdventurerClass, x: NDArray[np.float64], w: NDArray[np.float64] | None = None) -> float:
        weights = self.mu[cls] if w is None else w
        z = float(np.dot(weights, x))
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def predict_visit_proba(self, obs: VisitFeedback) -> float:
        boost = EVENT_CLASS_BOOST[obs.event].get(obs.character_class, 1.0)
        x = _glm_feature_vector(obs.mix, float(obs.price_gold), float(obs.level), boost, obs.class_reputation)
        return self._predict_raw(obs.character_class, x)

    def observe_tick(self, observations: list[VisitFeedback]) -> None:
        self.inventory.observe(observations)
        for obs in observations:
            if not obs.in_stock and not obs.purchased:
                continue
            cls = obs.character_class
            boost = EVENT_CLASS_BOOST[obs.event].get(cls, 1.0)
            y = 1.0 if obs.purchased else 0.0
            x_main = _glm_feature_vector(
                obs.mix, float(obs.price_gold), float(obs.level), boost, obs.class_reputation
            )
            p_main = self._predict_raw(cls, x_main)

            # Page-Hinkley drift check on in-stock Bernoulli residual (p - y).
            if self.ph[cls].update(p_main - y):
                self.drift_events += 1
                self.class_drift_pending[cls] = True
                self.prec[cls] = np.maximum(self.prior_prec * 0.7, self.prec[cls] * 0.22)
                self.mu[cls][1:16] *= 0.20
                self.class_best_buy_mix[cls] = None

            # Assortment feedback: a walk-out rejects every stocked shelf SKU, and a buy validates the bought SKU.
            updates: list[tuple[tuple[int, int, int, int], float, float]] = []
            if obs.purchased:
                updates.append((obs.mix, float(obs.price_gold), 1.0))
            elif obs.shelf_offers:
                for _, s_mix, s_price, stocked in obs.shelf_offers:
                    if stocked:
                        updates.append((s_mix, float(s_price), 0.0))
            else:
                updates.append((obs.mix, float(obs.price_gold), 0.0))

            for mix, price_g, target_y in updates:
                x = _glm_feature_vector(mix, price_g, float(obs.level), boost, obs.class_reputation)
                p = self._predict_raw(cls, x)
                self.prec[cls] = self.gamma * self.prec[cls] + (1.0 - self.gamma) * self.prior_prec
                var_y = max(0.05, p * (1.0 - p))
                self.prec[cls] += var_y * (x * x)
                grad = (target_y - p) * x - 0.02 * self.mu[cls]
                self.mu[cls] += grad / np.maximum(self.prec[cls], 0.35)
                self.mu[cls][16] = min(-0.25, float(self.mu[cls][16]))

            self.class_obs_count[cls] += 1
            self.class_recent_buys[cls].append(1 if obs.purchased else 0)
            if obs.purchased:
                self.class_best_buy_mix[cls] = obs.mix
                self.class_drift_pending[cls] = False

    def _thompson_weights(self, cls: AdventurerClass, scale: float = 0.85) -> NDArray[np.float64]:
        std = scale / np.sqrt(np.maximum(self.prec[cls], 0.35))
        return self.mu[cls] + self.rng.normal(0.0, 1.0, size=self.dim) * std

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]:
        tick = ctx.calendar.tick
        any_drift = any(self.class_drift_pending.values())
        cadence = 12 if any_drift else 18
        if tick < 18 or tick - self.last_rotation_tick < cadence:
            return []

        active = [r for r in ctx.recipes if r.active]
        if len(active) < 6:
            return []

        # Prioritize drifted classes or lowest recent conversion classes.
        target_cls = min(
            ADVENTURER_CLASSES,
            key=lambda c: (
                0 if self.class_drift_pending[c] else 1,
                sum(self.class_recent_buys[c]) / max(1, len(self.class_recent_buys[c])),
            ),
        )
        conv = sum(self.class_recent_buys[target_cls]) / max(1, len(self.class_recent_buys[target_cls]))
        if conv >= 0.58 and not self.class_drift_pending[target_cls]:
            return []

        # Submodular marginal-contribution retirement protects winning recipes for other classes.
        boost_map = {c: EVENT_CLASS_BOOST[ctx.event].get(c, 1.0) for c in ADVENTURER_CLASSES}
        score_matrix: dict[str, dict[AdventurerClass, float]] = {}
        for recipe in active:
            mix = recipe.mix.as_tuple()
            margin = max(4.0, recipe.price_gold - ESTIMATED_UNIT_COST_GOLD)
            score_matrix[recipe.sku] = {
                c: self._predict_raw(
                    c, _glm_feature_vector(mix, float(recipe.price_gold), 8.0, boost_map[c], ctx.reputation.get(c, 0.5))
                )
                * margin
                for c in ADVENTURER_CLASSES
            }

        outgoing = _select_marginal_retire_sku(active, score_matrix)
        if self.inventory.pending_retire_sku in {r.sku for r in active}:
            outgoing = next(r for r in active if r.sku == self.inventory.pending_retire_sku)
        if not self.inventory.ready_to_retire(outgoing.sku, ctx):
            return []
        kept_mixes = [r.mix.as_tuple() for r in active if r.sku != outgoing.sku]

        # Build candidate set: global simplex pool + local 5/10 ml neighbors around best recent buy.
        candidates: list[tuple[int, int, int, int]] = list(CANDIDATE_SIMPLEX_POOL)
        best_seen = self.class_best_buy_mix[target_cls]
        if best_seen is not None:
            candidates.extend(local_5ml_neighbors(best_seen, step=10))
            candidates.extend(local_5ml_neighbors(best_seen, step=5))

        w_sample = self._thompson_weights(target_cls, scale=1.05 if conv < 0.15 else 0.65)
        best_mix: tuple[int, int, int, int] | None = None
        best_score = -1e9
        best_price = 58
        rep = ctx.reputation.get(target_cls, 0.5)
        boost = boost_map[target_cls]
        for cand in candidates:
            if any(l1_distance(cand, km) < 15 for km in kept_mixes):
                continue
            for price in (52, 64, 76):
                x = _glm_feature_vector(cand, float(price), 8.0, boost, rep)
                score = self._predict_raw(target_cls, x, w=w_sample) * (price - ESTIMATED_UNIT_COST_GOLD)
                if score > best_score:
                    best_score = score
                    best_mix = cand
                    best_price = price

        if best_mix is None:
            return []

        self.rotation_counter += 1
        self.last_rotation_tick = tick
        self.class_drift_pending[target_cls] = False
        return [
            RecipeRotation(
                retire_sku=outgoing.sku,
                new_recipe=PotionRecipe(
                    sku=f"GLM_{target_cls[:3].upper()}_{self.rotation_counter:03d}",
                    name=f"{target_cls} Laplace #{self.rotation_counter}",
                    mix=PotionMix(*best_mix),
                    price_gold=best_price,
                    active=True,
                ),
            )
        ]

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        prices: dict[str, int] = {}
        traffic = ctx.trailing_class_visits
        total_t = sum(traffic.values()) + float(len(ADVENTURER_CLASSES))
        weights = {c: (traffic.get(c, 0.0) + 1.0) / total_t for c in ADVENTURER_CLASSES}

        for recipe in ctx.recipes:
            if not recipe.active:
                continue
            mix = recipe.mix.as_tuple()
            best_p = recipe.price_gold
            best_ev = -1e9
            for price in ONLINE_PRICE_GRID:
                ev = 0.0
                for c in ADVENTURER_CLASSES:
                    boost = EVENT_CLASS_BOOST[ctx.event].get(c, 1.0)
                    x = _glm_feature_vector(mix, float(price), 8.0, boost, ctx.reputation.get(c, 0.5))
                    ev += weights[c] * self._predict_raw(c, x) * (price - ESTIMATED_UNIT_COST_GOLD)
                if ev > best_ev:
                    best_ev = ev
                    best_p = price
            on_hand = ctx.snapshot.potion_inventory.get(recipe.sku, 0)
            prices[recipe.sku] = self.inventory.clearance_price(
                recipe, tick=ctx.calendar.tick, on_hand=on_hand, base_price=best_p
            )
        return prices

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        return self.inventory.choose_barrels(ctx, offers)

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        return self.inventory.choose_bottling(ctx)

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        return self.inventory.choose_capacity_upgrade(ctx)


@dataclass
class _GBDTObs:
    tick: int
    cls_idx: int
    features: NDArray[np.float64]
    mix: tuple[int, int, int, int]
    purchased: int


# Feature order for GBDT: [cls_idx(1), mix_4(4), rbf_15(15), price(1), level(1), boost(1), rep(1)] = 24 cols.
# Price (index 20) carries monotonic_cst = -1 so higher price strictly lowers conversion probability.
GBDT_MONOTONIC_CST: list[int] = [0] * 20 + [-1, 0, 0, 0]


class ClassicalGBDTBanditPolicy:
    """HistGradientBoosting bandit with recency weights, monotonic price constraints, ADWIN drift resets, and UCB exploration."""

    name = "classical_gbdt_ucb"

    def __init__(self, *, seed: int = 0) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed * 1013 + 31)
        self.inventory = SharedInventoryController()
        self.buffer: deque[_GBDTObs] = deque(maxlen=1800)
        self.adwin: dict[AdventurerClass, ADWINDetector] = {
            cls: ADWINDetector(delta=0.025, max_window=180) for cls in ADVENTURER_CLASSES
        }
        self.class_recent_buys: dict[AdventurerClass, deque[int]] = {
            cls: deque(maxlen=24) for cls in ADVENTURER_CLASSES
        }
        self.class_best_buy_mix: dict[AdventurerClass, tuple[int, int, int, int] | None] = dict.fromkeys(
            ADVENTURER_CLASSES, None
        )
        self.class_drift_pending: dict[AdventurerClass, bool] = dict.fromkeys(ADVENTURER_CLASSES, False)
        self.model: HistGradientBoostingClassifier | None = None
        self.last_fit_tick = -24
        self.last_rotation_tick = -20
        self.rotation_counter = 0
        self.drift_events = 0

    def _feat(
        self,
        cls: AdventurerClass,
        mix: tuple[int, int, int, int],
        price: float,
        level: float,
        boost: float,
        rep: float,
    ) -> NDArray[np.float64]:
        rbf = simplex_rbf_features(mix)
        return np.concatenate(
            [
                np.array([float(CLASS_TO_INDEX[cls])], dtype=np.float64),
                np.asarray(mix, dtype=np.float64) / 100.0,
                rbf,
                np.array([price / 100.0, level / 20.0, boost, rep], dtype=np.float64),
            ]
        )

    def _predict_rows(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.model is None:
            # Smooth cold-start price prior before first fit.
            prices = x[:, 20] * 100.0
            return 1.0 / (1.0 + np.exp((prices - 62.0) / 14.0))
        probs = self.model.predict_proba(x)
        if probs.shape[1] == 1:
            return np.full(len(x), 0.5, dtype=np.float64)
        return np.asarray(probs[:, 1], dtype=np.float64)

    def predict_visit_proba(self, obs: VisitFeedback) -> float:
        boost = EVENT_CLASS_BOOST[obs.event].get(obs.character_class, 1.0)
        x = self._feat(obs.character_class, obs.mix, float(obs.price_gold), float(obs.level), boost, obs.class_reputation)
        return float(self._predict_rows(x[None, :])[0])

    def _fit_model(self, current_tick: int) -> None:
        if len(self.buffer) < 40:
            return
        y = np.array([row.purchased for row in self.buffer], dtype=np.int64)
        if y.min() == y.max():
            return
        x = np.stack([row.features for row in self.buffer], axis=0)
        ages = np.array([max(0, current_tick - row.tick) for row in self.buffer], dtype=np.float64)
        sample_weight = np.exp(-ages / 96.0)
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=35,
            learning_rate=0.14,
            min_samples_leaf=12,
            l2_regularization=1.2,
            monotonic_cst=GBDT_MONOTONIC_CST,
            categorical_features=[0],
            random_state=self.seed,
        )
        clf.fit(x, y, sample_weight=sample_weight)
        self.model = clf
        self.last_fit_tick = current_tick

    def observe_tick(self, observations: list[VisitFeedback]) -> None:
        self.inventory.observe(observations)
        if not observations:
            return
        current_tick = observations[-1].tick
        drift_triggered = False

        for obs in observations:
            if not obs.in_stock and not obs.purchased:
                continue
            cls = obs.character_class
            boost = EVENT_CLASS_BOOST[obs.event].get(cls, 1.0)
            feat = self._feat(cls, obs.mix, float(obs.price_gold), float(obs.level), boost, obs.class_reputation)
            pred = float(self._predict_rows(feat[None, :])[0])
            abs_err = abs(pred - (1.0 if obs.purchased else 0.0))

            if self.adwin[cls].update(abs_err):
                self.drift_events += 1
                self.class_drift_pending[cls] = True
                self.class_best_buy_mix[cls] = None
                drift_triggered = True
                cls_idx = CLASS_TO_INDEX[cls]
                self.buffer = deque(
                    (r for r in self.buffer if r.cls_idx != cls_idx or current_tick - r.tick <= 14),
                    maxlen=self.buffer.maxlen,
                )

            if obs.purchased:
                self.buffer.append(
                    _GBDTObs(
                        tick=obs.tick,
                        cls_idx=CLASS_TO_INDEX[cls],
                        features=feat,
                        mix=obs.mix,
                        purchased=1,
                    )
                )
            elif obs.shelf_offers:
                for _, s_mix, s_price, stocked in obs.shelf_offers:
                    if stocked:
                        s_feat = self._feat(cls, s_mix, float(s_price), float(obs.level), boost, obs.class_reputation)
                        self.buffer.append(
                            _GBDTObs(
                                tick=obs.tick,
                                cls_idx=CLASS_TO_INDEX[cls],
                                features=s_feat,
                                mix=s_mix,
                                purchased=0,
                            )
                        )
            else:
                self.buffer.append(
                    _GBDTObs(
                        tick=obs.tick,
                        cls_idx=CLASS_TO_INDEX[cls],
                        features=feat,
                        mix=obs.mix,
                        purchased=0,
                    )
                )
            self.class_recent_buys[cls].append(1 if obs.purchased else 0)
            if obs.purchased:
                self.class_best_buy_mix[cls] = obs.mix
                self.class_drift_pending[cls] = False

        if drift_triggered or current_tick - self.last_fit_tick >= 32:
            self._fit_model(current_tick)

    def _simplex_ucb_bonus(self, cls: AdventurerClass, cand: tuple[int, int, int, int]) -> float:
        cls_idx = CLASS_TO_INDEX[cls]
        recent = [r.mix for r in list(self.buffer)[-360:] if r.cls_idx == cls_idx]
        if not recent:
            return 0.45
        eff_n = sum(math.exp(-l1_distance(cand, m) / 35.0) for m in recent)
        return 0.38 / math.sqrt(1.0 + eff_n)

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]:
        tick = ctx.calendar.tick
        any_drift = any(self.class_drift_pending.values())
        cadence = 14 if any_drift else 20
        if tick < 20 or tick - self.last_rotation_tick < cadence:
            return []
        active = [r for r in ctx.recipes if r.active]
        if len(active) < 6:
            return []

        target_cls = min(
            ADVENTURER_CLASSES,
            key=lambda c: (
                0 if self.class_drift_pending[c] else 1,
                sum(self.class_recent_buys[c]) / max(1, len(self.class_recent_buys[c])),
            ),
        )
        conv = sum(self.class_recent_buys[target_cls]) / max(1, len(self.class_recent_buys[target_cls]))
        if conv >= 0.58 and not self.class_drift_pending[target_cls]:
            return []

        # Submodular marginal-contribution retirement protects winning recipes for other classes.
        score_matrix: dict[str, dict[AdventurerClass, float]] = {}
        for recipe in active:
            rows = np.stack(
                [
                    self._feat(
                        c,
                        recipe.mix.as_tuple(),
                        float(recipe.price_gold),
                        8.0,
                        EVENT_CLASS_BOOST[ctx.event].get(c, 1.0),
                        ctx.reputation.get(c, 0.5),
                    )
                    for c in ADVENTURER_CLASSES
                ],
                axis=0,
            )
            preds_r = self._predict_rows(rows)
            margin = max(4.0, recipe.price_gold - ESTIMATED_UNIT_COST_GOLD)
            score_matrix[recipe.sku] = {
                c: float(preds_r[i]) * margin for i, c in enumerate(ADVENTURER_CLASSES)
            }

        outgoing = _select_marginal_retire_sku(active, score_matrix)
        if self.inventory.pending_retire_sku in {r.sku for r in active}:
            outgoing = next(r for r in active if r.sku == self.inventory.pending_retire_sku)
        if not self.inventory.ready_to_retire(outgoing.sku, ctx):
            return []
        kept_mixes = [r.mix.as_tuple() for r in active if r.sku != outgoing.sku]

        candidates: list[tuple[int, int, int, int]] = [
            c for c in CANDIDATE_SIMPLEX_POOL if all(l1_distance(c, km) >= 15 for km in kept_mixes)
        ]
        best_seen = self.class_best_buy_mix[target_cls]
        if best_seen is not None:
            for nb in local_5ml_neighbors(best_seen, step=10) + local_5ml_neighbors(best_seen, step=5):
                if all(l1_distance(nb, km) >= 15 for km in kept_mixes):
                    candidates.append(nb)
        if not candidates:
            return []

        boost = EVENT_CLASS_BOOST[ctx.event].get(target_cls, 1.0)
        rep = ctx.reputation.get(target_cls, 0.5)
        rows = np.stack([self._feat(target_cls, c, 60.0, 8.0, boost, rep) for c in candidates], axis=0)
        preds = self._predict_rows(rows)

        best_idx = 0
        best_ucb = -1e9
        for idx, cand in enumerate(candidates):
            ucb = float(preds[idx]) + self._simplex_ucb_bonus(target_cls, cand)
            if ucb > best_ucb:
                best_ucb = ucb
                best_idx = idx

        chosen_mix = candidates[best_idx]
        self.rotation_counter += 1
        self.last_rotation_tick = tick
        self.class_drift_pending[target_cls] = False
        return [
            RecipeRotation(
                retire_sku=outgoing.sku,
                new_recipe=PotionRecipe(
                    sku=f"GBDT_{target_cls[:3].upper()}_{self.rotation_counter:03d}",
                    name=f"{target_cls} GBDT #{self.rotation_counter}",
                    mix=PotionMix(*chosen_mix),
                    price_gold=60,
                    active=True,
                ),
            )
        ]

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        prices: dict[str, int] = {}
        traffic = ctx.trailing_class_visits
        total_t = sum(traffic.values()) + float(len(ADVENTURER_CLASSES))
        weights = np.array(
            [(traffic.get(c, 0.0) + 1.0) / total_t for c in ADVENTURER_CLASSES], dtype=np.float64
        )

        for recipe in ctx.recipes:
            if not recipe.active:
                continue
            mix = recipe.mix.as_tuple()
            batch_rows: list[NDArray[np.float64]] = []
            for price in ONLINE_PRICE_GRID:
                for c in ADVENTURER_CLASSES:
                    batch_rows.append(
                        self._feat(
                            c,
                            mix,
                            float(price),
                            8.0,
                            EVENT_CLASS_BOOST[ctx.event].get(c, 1.0),
                            ctx.reputation.get(c, 0.5),
                        )
                    )
            probs = self._predict_rows(np.stack(batch_rows, axis=0)).reshape(
                len(ONLINE_PRICE_GRID), len(ADVENTURER_CLASSES)
            )
            evs = np.sum(probs * weights[None, :], axis=1) * (
                np.asarray(ONLINE_PRICE_GRID, dtype=np.float64) - ESTIMATED_UNIT_COST_GOLD
            )
            best_p = ONLINE_PRICE_GRID[int(np.argmax(evs))]
            on_hand = ctx.snapshot.potion_inventory.get(recipe.sku, 0)
            prices[recipe.sku] = self.inventory.clearance_price(
                recipe, tick=ctx.calendar.tick, on_hand=on_hand, base_price=best_p
            )
        return prices

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        return self.inventory.choose_barrels(ctx, offers)

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        return self.inventory.choose_bottling(ctx)

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        return self.inventory.choose_capacity_upgrade(ctx)


class _ContinualEntityEnsembleNet(nn.Module):
    """Tabular MLP with entity embeddings, LayerNorm, GELU, and five bootstrapped Thompson Sampling heads."""

    def __init__(self, *, n_classes: int = 6, embed_dim: int = 8, n_heads: int = 5) -> None:
        super().__init__()
        self.cls_emb = nn.Embedding(n_classes, embed_dim)
        # Input: class emb (8) + mix (4) + RBF anchors (15) + [price, level, boost, rep] (4) = 31.
        self.fc1 = nn.Linear(embed_dim + 23, 48)
        self.ln1 = nn.LayerNorm(48)
        self.fc2 = nn.Linear(48, 32)
        self.ln2 = nn.LayerNorm(32)
        self.act = nn.GELU()
        self.heads = nn.Linear(32, n_heads)
        self.register_buffer("anchors", torch.tensor(SIMPLEX_RBF_ANCHORS, dtype=torch.float32))

    def forward(self, cls_idx: Tensor, mix_ml: Tensor, scalars: Tensor) -> Tensor:
        # Compute differentiable L1-RBF features inside torch so mix_ml supports direct gradient ascent.
        anchors = self.anchors
        assert isinstance(anchors, Tensor)
        dists = torch.sum(torch.abs(mix_ml.unsqueeze(1) - anchors.unsqueeze(0)), dim=2)
        rbf = torch.exp(-dists / float(RBF_SIGMA_ML))
        emb = self.cls_emb(cls_idx)
        x = torch.cat([emb, mix_ml / 100.0, rbf, scalars], dim=1)
        h = self.act(self.ln1(self.fc1(x)))
        h = self.act(self.ln2(self.fc2(h)))
        logits: Tensor = self.heads(h)
        return logits


@dataclass
class _NeuralObs:
    tick: int
    cls_idx: int
    mix: tuple[int, int, int, int]
    scalars: tuple[float, float, float, float]
    purchased: float
    head_mask: tuple[float, ...]


class NeuralContinualBanditPolicy:
    """Online PyTorch ensemble bandit supporting both 'naive' and 'plastic' continual learning modes."""

    def __init__(
        self,
        *,
        seed: int = 0,
        mode: Literal["naive", "plastic"] = "plastic",
        n_heads: int = 5,
    ) -> None:
        self.mode = mode
        self.name = f"neural_{mode}"
        self.seed = seed
        self.n_heads = n_heads
        self.rng = np.random.default_rng(seed * 1307 + (11 if mode == "plastic" else 23))
        torch.manual_seed(seed * 97 + (5 if mode == "plastic" else 19))

        self.inventory = SharedInventoryController()
        self.net = _ContinualEntityEnsembleNet(n_classes=len(ADVENTURER_CLASSES), n_heads=n_heads)
        # Snapshot initial weights theta_0 for L2-Init regenerative regularization in 'plastic' mode.
        self.init_params: list[Tensor] = [p.detach().clone() for p in self.net.parameters()]
        self.lr = 4e-3 if mode == "plastic" else 2.5e-3
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

        self.buffer: deque[_NeuralObs] = deque(maxlen=1600 if mode == "plastic" else 3600)
        self.ph: dict[AdventurerClass, PageHinkleyDetector] = {
            cls: PageHinkleyDetector(delta=0.015, threshold=2.4, min_samples=18)
            for cls in ADVENTURER_CLASSES
        }
        self.class_recent_buys: dict[AdventurerClass, deque[int]] = {
            cls: deque(maxlen=24) for cls in ADVENTURER_CLASSES
        }
        self.class_best_buy_mix: dict[AdventurerClass, tuple[int, int, int, int] | None] = dict.fromkeys(
            ADVENTURER_CLASSES, None
        )
        self.class_drift_pending: dict[AdventurerClass, bool] = dict.fromkeys(ADVENTURER_CLASSES, False)
        self.last_train_tick = -12
        self.last_shrink_tick = -36
        self.last_rotation_tick = -18
        self.rotation_counter = 0
        self.drift_events = 0

    def _scalars(self, price: float, level: float, boost: float, rep: float) -> tuple[float, float, float, float]:
        return ((price - 65.0) / 35.0, (level - 8.0) / 10.0, boost - 1.0, rep - 0.5)

    def _shrink_and_perturb(self) -> None:
        """Restore neural plasticity on drift by mixing weights (theta <- 0.80*theta + 0.20*theta_fresh) and resetting AdamW moments."""
        fresh = _ContinualEntityEnsembleNet(n_classes=len(ADVENTURER_CLASSES), n_heads=self.n_heads)
        with torch.no_grad():
            for p, p_fresh in zip(self.net.parameters(), fresh.parameters(), strict=True):
                p.mul_(0.80).add_(p_fresh, alpha=0.20)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

    def predict_visit_proba(self, obs: VisitFeedback) -> float:
        boost = EVENT_CLASS_BOOST[obs.event].get(obs.character_class, 1.0)
        self.net.eval()
        with torch.no_grad():
            cls_t = torch.tensor([CLASS_TO_INDEX[obs.character_class]], dtype=torch.long)
            mix_t = torch.tensor([obs.mix], dtype=torch.float32)
            sc_t = torch.tensor([self._scalars(float(obs.price_gold), float(obs.level), boost, obs.class_reputation)], dtype=torch.float32)
            probs = torch.sigmoid(self.net(cls_t, mix_t, sc_t))
            return float(probs.mean().item())

    def _train_steps(self, current_tick: int, steps: int = 6) -> None:
        n = len(self.buffer)
        if n < 24:
            return
        items = list(self.buffer)
        batch_size = min(64, n)

        if self.mode == "plastic":
            ages = np.array([max(0, current_tick - row.tick) for row in items], dtype=np.float64)
            weights = np.exp(-ages / 84.0)
            sample_probs = weights / np.sum(weights)
        else:
            sample_probs = np.full(n, 1.0 / n, dtype=np.float64)

        self.net.train()
        bce = nn.BCEWithLogitsLoss(reduction="none")
        for _ in range(steps):
            idxs = self.rng.choice(n, size=batch_size, replace=n < batch_size, p=sample_probs)
            cls_t = torch.tensor([items[i].cls_idx for i in idxs], dtype=torch.long)
            mix_t = torch.tensor([items[i].mix for i in idxs], dtype=torch.float32)
            sc_t = torch.tensor([items[i].scalars for i in idxs], dtype=torch.float32)
            y_t = torch.tensor([[items[i].purchased] * self.n_heads for i in idxs], dtype=torch.float32)
            mask_t = torch.tensor([items[i].head_mask for i in idxs], dtype=torch.float32)

            logits = self.net(cls_t, mix_t, sc_t)
            loss_mat = bce(logits, y_t) * mask_t
            loss = loss_mat.sum() / torch.clamp(mask_t.sum(), min=1.0)

            if self.mode == "plastic":
                # L2-Init regenerative regularization prevents dormant units and weight norm explosion.
                l2_init = torch.tensor(0.0, dtype=torch.float32)
                for p, p0 in zip(self.net.parameters(), self.init_params, strict=True):
                    l2_init = l2_init + torch.sum((p - p0) ** 2)
                loss = loss + 1.5e-3 * l2_init

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            self.optimizer.step()

        self.last_train_tick = current_tick

    def observe_tick(self, observations: list[VisitFeedback]) -> None:
        self.inventory.observe(observations)
        if not observations:
            return
        current_tick = observations[-1].tick
        drift_fired = False

        for obs in observations:
            if not obs.in_stock and not obs.purchased:
                continue
            cls = obs.character_class
            boost = EVENT_CLASS_BOOST[obs.event].get(cls, 1.0)
            pred = self.predict_visit_proba(obs)
            y = 1.0 if obs.purchased else 0.0

            if self.mode == "plastic" and self.ph[cls].update(pred - y):
                self.drift_events += 1
                self.class_drift_pending[cls] = True
                self.class_best_buy_mix[cls] = None
                drift_fired = True
                cls_idx = CLASS_TO_INDEX[cls]
                self.buffer = deque(
                    (r for r in self.buffer if r.cls_idx != cls_idx or current_tick - r.tick <= 14),
                    maxlen=self.buffer.maxlen,
                )

            def _make_mask() -> tuple[float, ...]:
                m = tuple(1.0 if float(self.rng.random()) < 0.75 else 0.0 for _ in range(self.n_heads))
                return m if sum(m) > 0.0 else (1.0,) + (0.0,) * (self.n_heads - 1)

            if obs.purchased:
                self.buffer.append(
                    _NeuralObs(
                        tick=obs.tick,
                        cls_idx=CLASS_TO_INDEX[cls],
                        mix=obs.mix,
                        scalars=self._scalars(float(obs.price_gold), float(obs.level), boost, obs.class_reputation),
                        purchased=1.0,
                        head_mask=_make_mask(),
                    )
                )
            elif obs.shelf_offers:
                for _, s_mix, s_price, stocked in obs.shelf_offers:
                    if stocked:
                        self.buffer.append(
                            _NeuralObs(
                                tick=obs.tick,
                                cls_idx=CLASS_TO_INDEX[cls],
                                mix=s_mix,
                                scalars=self._scalars(float(s_price), float(obs.level), boost, obs.class_reputation),
                                purchased=0.0,
                                head_mask=_make_mask(),
                            )
                        )
            else:
                self.buffer.append(
                    _NeuralObs(
                        tick=obs.tick,
                        cls_idx=CLASS_TO_INDEX[cls],
                        mix=obs.mix,
                        scalars=self._scalars(float(obs.price_gold), float(obs.level), boost, obs.class_reputation),
                        purchased=0.0,
                        head_mask=_make_mask(),
                    )
                )

            self.class_recent_buys[cls].append(1 if obs.purchased else 0)
            if obs.purchased:
                self.class_best_buy_mix[cls] = obs.mix
                self.class_drift_pending[cls] = False

        if drift_fired and self.mode == "plastic" and current_tick - self.last_shrink_tick >= 28:
            self._shrink_and_perturb()
            self.last_shrink_tick = current_tick
            self._train_steps(current_tick, steps=10)
        elif current_tick - self.last_train_tick >= 12:
            self._train_steps(current_tick, steps=6 if self.mode == "plastic" else 4)

    def _differentiable_simplex_ascent(
        self,
        cls: AdventurerClass,
        *,
        head_idx: int,
        boost: float,
        rep: float,
        start_mix: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        """Optimize 100*softmax(z) directly through the frozen neural network via PyTorch autograd."""
        self.net.eval()
        init_probs = np.maximum(np.asarray(start_mix, dtype=np.float32) / 100.0, 0.03)
        init_probs = init_probs / init_probs.sum()
        z = torch.tensor(np.log(init_probs), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.35)
        cls_t = torch.tensor([CLASS_TO_INDEX[cls]], dtype=torch.long)
        sc_t = torch.tensor([self._scalars(60.0, 8.0, boost, rep)], dtype=torch.float32)

        for _ in range(10):
            mix_ml = 100.0 * torch.softmax(z, dim=0).unsqueeze(0)
            logit = self.net(cls_t, mix_ml, sc_t)[0, head_idx]
            loss = -torch.sigmoid(logit)
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()

        probs_np = torch.softmax(z.detach(), dim=0).numpy()
        snapped = snap_mix_to_5ml(
            (float(probs_np[0]), float(probs_np[1]), float(probs_np[2]), float(probs_np[3]))
        )
        return snapped.as_tuple()

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]:
        tick = ctx.calendar.tick
        any_drift = any(self.class_drift_pending.values())
        cadence = 12 if (self.mode == "plastic" and any_drift) else 18
        if tick < 18 or tick - self.last_rotation_tick < cadence:
            return []
        active = [r for r in ctx.recipes if r.active]
        if len(active) < 6:
            return []

        target_cls = min(
            ADVENTURER_CLASSES,
            key=lambda c: (
                0 if self.class_drift_pending[c] else 1,
                sum(self.class_recent_buys[c]) / max(1, len(self.class_recent_buys[c])),
            ),
        )
        conv = sum(self.class_recent_buys[target_cls]) / max(1, len(self.class_recent_buys[target_cls]))
        if conv >= 0.58 and not self.class_drift_pending[target_cls]:
            return []

        # Submodular marginal-contribution retirement via ensemble mean predictions.
        self.net.eval()
        score_matrix: dict[str, dict[AdventurerClass, float]] = {}
        with torch.no_grad():
            for recipe in active:
                cls_t = torch.arange(len(ADVENTURER_CLASSES), dtype=torch.long)
                mix_t = torch.tensor([recipe.mix.as_tuple()] * len(ADVENTURER_CLASSES), dtype=torch.float32)
                sc_t = torch.tensor(
                    [
                        self._scalars(
                            float(recipe.price_gold),
                            8.0,
                            EVENT_CLASS_BOOST[ctx.event].get(c, 1.0),
                            ctx.reputation.get(c, 0.5),
                        )
                        for c in ADVENTURER_CLASSES
                    ],
                    dtype=torch.float32,
                )
                probs_c = torch.sigmoid(self.net(cls_t, mix_t, sc_t)).mean(dim=1).numpy()
                margin = max(4.0, recipe.price_gold - ESTIMATED_UNIT_COST_GOLD)
                score_matrix[recipe.sku] = {
                    c: float(probs_c[i]) * margin for i, c in enumerate(ADVENTURER_CLASSES)
                }

        outgoing = _select_marginal_retire_sku(active, score_matrix)
        if self.inventory.pending_retire_sku in {r.sku for r in active}:
            outgoing = next(r for r in active if r.sku == self.inventory.pending_retire_sku)
        if not self.inventory.ready_to_retire(outgoing.sku, ctx):
            return []
        kept_mixes = [r.mix.as_tuple() for r in active if r.sku != outgoing.sku]

        # Sample one Thompson head + score candidate pool + differentiable simplex refinement (plastic mode).
        head_idx = int(self.rng.integers(0, self.n_heads))
        boost = EVENT_CLASS_BOOST[ctx.event].get(target_cls, 1.0)
        rep = ctx.reputation.get(target_cls, 0.5)
        candidates: list[tuple[int, int, int, int]] = [
            c for c in CANDIDATE_SIMPLEX_POOL if all(l1_distance(c, km) >= 15 for km in kept_mixes)
        ]
        best_seen = self.class_best_buy_mix[target_cls]
        if best_seen is not None:
            for nb in local_5ml_neighbors(best_seen, step=10) + local_5ml_neighbors(best_seen, step=5):
                if all(l1_distance(nb, km) >= 15 for km in kept_mixes):
                    candidates.append(nb)
        if not candidates:
            return []

        with torch.no_grad():
            cls_t = torch.full((len(candidates),), CLASS_TO_INDEX[target_cls], dtype=torch.long)
            mix_t = torch.tensor(candidates, dtype=torch.float32)
            sc_t = torch.tensor([self._scalars(60.0, 8.0, boost, rep)] * len(candidates), dtype=torch.float32)
            all_probs = torch.sigmoid(self.net(cls_t, mix_t, sc_t))
            ts_scores = all_probs[:, head_idx].numpy()
            if self.mode == "plastic":
                # Add ensemble epistemic std bonus for Thompson + uncertainty exploration on cold Purists.
                ts_scores = ts_scores + 0.45 * all_probs.std(dim=1).numpy()

        chosen = candidates[int(np.argmax(ts_scores))]
        if self.mode == "plastic":
            refined = self._differentiable_simplex_ascent(
                target_cls, head_idx=head_idx, boost=boost, rep=rep, start_mix=chosen
            )
            if all(l1_distance(refined, km) >= 15 for km in kept_mixes):
                chosen = refined

        self.rotation_counter += 1
        self.last_rotation_tick = tick
        self.class_drift_pending[target_cls] = False
        prefix = "NNP" if self.mode == "plastic" else "NNN"
        return [
            RecipeRotation(
                retire_sku=outgoing.sku,
                new_recipe=PotionRecipe(
                    sku=f"{prefix}_{target_cls[:3].upper()}_{self.rotation_counter:03d}",
                    name=f"{target_cls} Neural #{self.rotation_counter}",
                    mix=PotionMix(*chosen),
                    price_gold=60,
                    active=True,
                ),
            )
        ]

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        prices: dict[str, int] = {}
        traffic = ctx.trailing_class_visits
        total_t = sum(traffic.values()) + float(len(ADVENTURER_CLASSES))
        weights = np.array(
            [(traffic.get(c, 0.0) + 1.0) / total_t for c in ADVENTURER_CLASSES], dtype=np.float64
        )

        self.net.eval()
        with torch.no_grad():
            for recipe in ctx.recipes:
                if not recipe.active:
                    continue
                mix = recipe.mix.as_tuple()
                n_p = len(ONLINE_PRICE_GRID)
                n_c = len(ADVENTURER_CLASSES)
                cls_t = torch.tensor(list(range(n_c)) * n_p, dtype=torch.long)
                mix_t = torch.tensor([mix] * (n_p * n_c), dtype=torch.float32)
                sc_rows = [
                    self._scalars(
                        float(price),
                        8.0,
                        EVENT_CLASS_BOOST[ctx.event].get(c, 1.0),
                        ctx.reputation.get(c, 0.5),
                    )
                    for price in ONLINE_PRICE_GRID
                    for c in ADVENTURER_CLASSES
                ]
                sc_t = torch.tensor(sc_rows, dtype=torch.float32)
                mean_probs = (
                    torch.sigmoid(self.net(cls_t, mix_t, sc_t)).mean(dim=1).numpy().reshape(n_p, n_c)
                )
                evs = np.sum(mean_probs * weights[None, :], axis=1) * (
                    np.asarray(ONLINE_PRICE_GRID, dtype=np.float64) - ESTIMATED_UNIT_COST_GOLD
                )
                best_p = ONLINE_PRICE_GRID[int(np.argmax(evs))]
                on_hand = ctx.snapshot.potion_inventory.get(recipe.sku, 0)
                prices[recipe.sku] = self.inventory.clearance_price(
                    recipe, tick=ctx.calendar.tick, on_hand=on_hand, base_price=best_p
                )
        return prices

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        return self.inventory.choose_barrels(ctx, offers)

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        return self.inventory.choose_bottling(ctx)

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        return self.inventory.choose_capacity_upgrade(ctx)
