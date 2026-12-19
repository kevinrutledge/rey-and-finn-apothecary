"""Classic ML (Logistic and HistGradientBoosting) and PyTorch entity embedding MLP models with a policy planner."""

from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import Tensor, nn

from apothecary.ledger import CAPACITY_COST_GOLD, CHANNELS, Channel
from apothecary.ml.dataset import CAT_CARDINALITIES, CONTINUOUS_FEATURE_NAMES, single_context_arrays
from apothecary.policies import BarrelOrder, BrewOrder, CapacityOrder, PolicyContext
from apothecary.world import (
    ADVENTURER_CLASSES,
    CLASS_PEAK_DAYS,
    CLASS_PEAK_HOUR,
    EVENT_CLASS_BOOST,
    BarrelOffer,
    circular_hour_affinity,
)

__all__ = [
    "CANDIDATE_PRICES",
    "NEWSVENDOR_TAU",
    "ConversionPredictor",
    "GBDTConversionModel",
    "LearnedShopPolicy",
    "LinearConversionModel",
    "NeuralApothecaryModel",
    "brier_score",
    "expected_calibration_error",
    "newsvendor_pinball_loss",
]

# Asymmetric Newsvendor quantile (stockout margin loss ~65g vs. holding cost ~20g -> tau = 0.70).
NEWSVENDOR_TAU = 0.70

# Candidate price grid searched by learned policies to maximize expected margin per visit.
CANDIDATE_PRICES: tuple[int, ...] = (44, 52, 60, 68, 76, 84, 92, 102, 114, 128)

# Approximate wholesale liquid cost per 100 ml potion used for expected-margin pricing.
APPROX_POTION_UNIT_COST_GOLD = 18.0

# Learned policy capacity expansion floor (reinvest surplus cash aggressively once profitable).
LEARNED_CAPACITY_GOLD_FLOOR = 1_850

# Expected calibration error bin count.
ECE_BINS = 10


class ConversionPredictor(Protocol):
    def predict_buy_proba(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
    ) -> NDArray[np.float64]: ...


def brier_score(y_true: NDArray[np.int64], probs: NDArray[np.float64]) -> float:
    return float(np.mean((probs - y_true.astype(np.float64)) ** 2))


def expected_calibration_error(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    n_bins: int = ECE_BINS,
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    y_f = y_true.astype(np.float64)
    total = len(y_f)
    if total == 0:
        return 0.0
    ece = 0.0
    for idx in range(n_bins):
        low = edges[idx]
        high = edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / total) * abs(float(y_f[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def newsvendor_pinball_loss(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
    *,
    tau: float = NEWSVENDOR_TAU,
) -> float:
    diff = y_true - y_pred
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return float(np.mean(loss))


class LinearConversionModel:
    """Logistic regression baseline with one-hot categorical features and standardized continuous inputs."""

    def __init__(self) -> None:
        self.encoder = OneHotEncoder(
            categories=[list(range(card)) for card in CAT_CARDINALITIES],
            sparse_output=False,
            handle_unknown="ignore",
        )
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=1000)

    def fit(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
        y_buy: NDArray[np.int64],
    ) -> "LinearConversionModel":
        cat_enc = self.encoder.fit_transform(cat_x)
        cont_scaled = self.scaler.fit_transform(cont_x)
        design = np.hstack([cat_enc, cont_scaled])
        self.clf.fit(design, y_buy)
        return self

    def predict_buy_proba(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        cat_enc = self.encoder.transform(cat_x)
        cont_scaled = self.scaler.transform(cont_x)
        design = np.hstack([cat_enc, cont_scaled])
        return np.asarray(self.clf.predict_proba(design)[:, 1], dtype=np.float64)


class GBDTConversionModel:
    """Histogram gradient-boosted decision trees with native categorical splits."""

    def __init__(self, *, seed: int = 0) -> None:
        self.clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=0.5,
            categorical_features=[0, 1, 2],
            random_state=seed,
        )

    def fit(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
        y_buy: NDArray[np.int64],
    ) -> "GBDTConversionModel":
        design = np.hstack([cat_x.astype(np.float32), cont_x])
        self.clf.fit(design, y_buy)
        return self

    def predict_buy_proba(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        design = np.hstack([cat_x.astype(np.float32), cont_x])
        return np.asarray(self.clf.predict_proba(design)[:, 1], dtype=np.float64)


class ApothecaryEntityMLP(nn.Module):
    """PyTorch tabular MLP with entity embeddings and dual conversion + Newsvendor quantile heads."""

    def __init__(self, continuous_dim: int, emb_dim: int = 4) -> None:
        super().__init__()
        self.class_emb = nn.Embedding(CAT_CARDINALITIES[0], emb_dim)
        self.event_emb = nn.Embedding(CAT_CARDINALITIES[1], emb_dim)
        self.day_emb = nn.Embedding(CAT_CARDINALITIES[2], emb_dim)

        in_dim = emb_dim * 3 + continuous_dim
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.buy_head = nn.Linear(32, 1)
        self.quantile_gold_head = nn.Linear(32, 1)

    def forward(self, cat_x: Tensor, cont_x: Tensor) -> tuple[Tensor, Tensor]:
        c0 = self.class_emb(cat_x[:, 0])
        c1 = self.event_emb(cat_x[:, 1])
        c2 = self.day_emb(cat_x[:, 2])
        hidden = self.backbone(torch.cat([c0, c1, c2, cont_x], dim=1))
        return (self.buy_head(hidden).squeeze(-1), self.quantile_gold_head(hidden).squeeze(-1))


class NeuralApothecaryModel:
    """Seeded PyTorch tabular entity-embedding model with Season 3 validation early stopping."""

    def __init__(
        self,
        *,
        seed: int = 0,
        epochs: int = 35,
        batch_size: int = 256,
        lr: float = 3e-3,
        patience: int = 6,
    ) -> None:
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.scaler = StandardScaler()
        self.net = ApothecaryEntityMLP(continuous_dim=len(CONTINUOUS_FEATURE_NAMES))

    def fit(
        self,
        cat_train: NDArray[np.int64],
        cont_train: NDArray[np.float32],
        y_train_buy: NDArray[np.int64],
        y_train_gold: NDArray[np.float32],
        cat_val: NDArray[np.int64],
        cont_val: NDArray[np.float32],
        y_val_buy: NDArray[np.int64],
        y_val_gold: NDArray[np.float32],
    ) -> "NeuralApothecaryModel":
        torch.manual_seed(self.seed)
        np_rng = np.random.default_rng(self.seed)
        self.net = ApothecaryEntityMLP(continuous_dim=cont_train.shape[1])

        tr_cont = self.scaler.fit_transform(cont_train).astype(np.float32)
        va_cont = self.scaler.transform(cont_val).astype(np.float32)

        t_cat_tr = torch.from_numpy(cat_train.astype(np.int64))
        t_cont_tr = torch.from_numpy(tr_cont)
        t_buy_tr = torch.from_numpy(y_train_buy.astype(np.float32))
        t_gold_tr = torch.from_numpy(y_train_gold.astype(np.float32) / 100.0)

        t_cat_va = torch.from_numpy(cat_val.astype(np.int64))
        t_cont_va = torch.from_numpy(va_cont)
        t_buy_va = torch.from_numpy(y_val_buy.astype(np.float32))

        bce = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        best_val_loss = float("inf")
        best_state: dict[str, Tensor] | None = None
        stale_epochs = 0
        n_rows = len(t_cat_tr)

        for _ in range(self.epochs):
            self.net.train()
            perm = np_rng.permutation(n_rows)
            for start in range(0, n_rows, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                logits, q_gold = self.net(t_cat_tr[idx], t_cont_tr[idx])
                loss_bce = bce(logits, t_buy_tr[idx])
                diff = t_gold_tr[idx] - q_gold
                loss_pinball = torch.mean(torch.maximum(NEWSVENDOR_TAU * diff, (NEWSVENDOR_TAU - 1.0) * diff))
                loss = loss_bce + 0.25 * loss_pinball
                loss.backward()
                optimizer.step()
            scheduler.step()

            self.net.eval()
            with torch.no_grad():
                val_logits, _ = self.net(t_cat_va, t_cont_va)
                val_loss = float(bce(val_logits, t_buy_va).item())

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_buy_proba(
        self,
        cat_x: NDArray[np.int64],
        cont_x: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        scaled = self.scaler.transform(cont_x).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            logits, _ = self.net(torch.from_numpy(cat_x.astype(np.int64)), torch.from_numpy(scaled))
            probs = torch.sigmoid(logits).numpy()
        return np.asarray(probs, dtype=np.float64)


class LearnedShopPolicy:
    """Closed-loop profit-maximizing pricing, bottling, and barrel planner driven by a ConversionPredictor."""

    def __init__(self, *, name: str, predictor: ConversionPredictor) -> None:
        self.name = name
        self.predictor = predictor
        self.score_cache: dict[tuple[object, ...], dict[str, tuple[int, float]]] = {}

    def expected_class_mix(self, ctx: PolicyContext) -> dict[str, float]:
        weights: dict[str, float] = {}
        for cls in ADVENTURER_CLASSES:
            day_boost = 1.45 if ctx.calendar.day_index in CLASS_PEAK_DAYS[cls] else 0.90
            hour_boost = circular_hour_affinity(ctx.calendar.hour, CLASS_PEAK_HOUR[cls])
            event_boost = EVENT_CLASS_BOOST[ctx.event].get(cls, 1.0)
            rep_boost = 0.65 + 0.85 * ctx.reputation.get(cls, 0.5)
            weights[cls] = day_boost * hour_boost * event_boost * rep_boost
        total = sum(weights.values())
        return {cls: val / total for cls, val in weights.items()}

    def score_all_active_skus(self, ctx: PolicyContext) -> dict[str, tuple[int, float]]:
        active = [r for r in ctx.recipes if r.active]
        if not active:
            return {}

        rep_bucket = tuple(round(ctx.reputation.get(c, 0.5), 1) for c in ADVENTURER_CLASSES)
        sku_sig = tuple((r.sku, r.mix.as_tuple()) for r in active)
        cache_key: tuple[object, ...] = (ctx.calendar.day_index, ctx.calendar.hour, ctx.event, rep_bucket, sku_sig)
        cached = self.score_cache.get(cache_key)
        if cached is not None:
            return cached

        class_mix = self.expected_class_mix(ctx)
        cat_rows: list[list[int]] = []
        cont_rows: list[list[float]] = []

        for recipe in active:
            sku_mix = recipe.mix.as_tuple()
            for price in CANDIDATE_PRICES:
                for cls in ADVENTURER_CLASSES:
                    cat, cont = single_context_arrays(
                        character_class=cls,
                        event=ctx.event,
                        day_index=ctx.calendar.day_index,
                        hour=ctx.calendar.hour,
                        level=8.5,
                        red=sku_mix[0],
                        green=sku_mix[1],
                        blue=sku_mix[2],
                        dark=sku_mix[3],
                        price_gold=price,
                        class_reputation=ctx.reputation.get(cls, 0.5),
                        trailing_class_visits=ctx.trailing_class_visits.get(cls, 2.0),
                    )
                    cat_rows.append(cat)
                    cont_rows.append(cont)

        probs = self.predictor.predict_buy_proba(
            np.asarray(cat_rows, dtype=np.int64),
            np.asarray(cont_rows, dtype=np.float32),
        )
        n_cls = len(ADVENTURER_CLASSES)
        n_prices = len(CANDIDATE_PRICES)
        weights = np.array([class_mix[c] for c in ADVENTURER_CLASSES], dtype=np.float64)

        scores: dict[str, tuple[int, float]] = {}
        for r_idx, recipe in enumerate(active):
            best_price = 68
            best_margin = -1.0
            base = r_idx * n_prices * n_cls
            for p_idx, price in enumerate(CANDIDATE_PRICES):
                start = base + p_idx * n_cls
                exp_conversion = float(np.dot(weights, probs[start : start + n_cls]))
                exp_margin = (float(price) - APPROX_POTION_UNIT_COST_GOLD) * exp_conversion
                if exp_margin > best_margin:
                    best_margin = exp_margin
                    best_price = price
            scores[recipe.sku] = (best_price, max(0.0, best_margin))

        self.score_cache[cache_key] = scores
        return scores

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        scores = self.score_all_active_skus(ctx)
        return {sku: price for sku, (price, _) in scores.items()}

    def channel_demand_weights(self, ctx: PolicyContext) -> dict[Channel, float]:
        scores = self.score_all_active_skus(ctx)
        channel_weights: dict[Channel, float] = dict.fromkeys(CHANNELS, 0.05)
        for recipe in ctx.recipes:
            if not recipe.active or recipe.sku not in scores:
                continue
            _, exp_margin = scores[recipe.sku]
            stock_shortfall = max(0.25, 1.0 - ctx.snapshot.potion_inventory.get(recipe.sku, 0) / 14.0)
            priority = exp_margin * stock_shortfall
            mix = recipe.mix.as_dict()
            for ch in CHANNELS:
                channel_weights[ch] += priority * (mix[ch] / 100.0)
        return channel_weights

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        remaining_gold = ctx.snapshot.gold
        remaining_ml = ctx.snapshot.ml_capacity - ctx.snapshot.total_ml
        if remaining_gold < 90 or remaining_ml < 500:
            return []

        # Cold-start liquidity safeguard: if cash can buy only one small barrel, pick Red to brew immediately.
        if ctx.snapshot.total_ml == 0 and remaining_gold < 190:
            red_small = [o for o in offers if o.channel == "red" and o.price_gold <= remaining_gold]
            if red_small:
                best_red = max(red_small, key=lambda o: o.ml_per_barrel / o.price_gold)
                return [BarrelOrder(offer=best_red, quantity=1)]

        weights = self.channel_demand_weights(ctx)
        channel_order = sorted(
            CHANNELS,
            key=lambda ch: weights[ch] / max(100.0, float(ctx.snapshot.liquid_ml[ch]) + 100.0),
            reverse=True,
        )
        orders: list[BarrelOrder] = []
        for ch in channel_order:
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
        free_slots = ctx.snapshot.potion_capacity - ctx.snapshot.total_potions
        if not active or free_slots <= 0:
            return []

        scores = self.score_all_active_skus(ctx)
        margins = {r.sku: scores[r.sku][1] for r in active if r.sku in scores}
        available_ml: dict[Channel, int] = dict(ctx.snapshot.liquid_ml)
        stock = {r.sku: ctx.snapshot.potion_inventory.get(r.sku, 0) for r in active}
        planned: dict[str, int] = {r.sku: 0 for r in active}

        while free_slots > 0:
            progressed = False
            ranked = sorted(
                active,
                key=lambda r: margins[r.sku] / (1.0 + 0.35 * (stock[r.sku] + planned[r.sku])),
                reverse=True,
            )
            for recipe in ranked:
                mix = recipe.mix.as_dict()
                if all(available_ml[ch] >= mix[ch] for ch in CHANNELS):
                    for ch in CHANNELS:
                        available_ml[ch] -= mix[ch]
                    planned[recipe.sku] += 1
                    free_slots -= 1
                    progressed = True
                    break
            if not progressed:
                break

        return [BrewOrder(sku=sku, quantity=qty) for sku, qty in planned.items() if qty > 0]

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        if ctx.snapshot.gold < LEARNED_CAPACITY_GOLD_FLOOR:
            return CapacityOrder(potion_units=0, ml_units=0)
        potion_util = ctx.snapshot.total_potions / max(1, ctx.snapshot.potion_capacity)
        ml_util = ctx.snapshot.total_ml / max(1, ctx.snapshot.ml_capacity)
        if potion_util >= 0.72 and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 850:
            return CapacityOrder(potion_units=1, ml_units=0)
        if ml_util >= 0.72 and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 850:
            return CapacityOrder(potion_units=0, ml_units=1)
        return CapacityOrder(potion_units=0, ml_units=0)
