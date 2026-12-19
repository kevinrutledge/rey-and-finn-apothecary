"""Shop operating policies for manual control, static heuristic rules, and Operations Research data analytics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from apothecary.ledger import (
    CAPACITY_COST_GOLD,
    CHANNELS,
    Channel,
    LedgerSnapshot,
    PotionMix,
    PotionRecipe,
)
from apothecary.world import (
    ADVENTURER_CLASSES,
    AdventurerClass,
    BarrelOffer,
    CalendarTime,
    WorldEvent,
    l1_distance,
)

__all__ = [
    "AdaptiveShopPolicy",
    "AnalyticsHeuristicPolicy",
    "BarrelOrder",
    "BrewOrder",
    "CapacityOrder",
    "HeuristicPolicy",
    "ManualPolicy",
    "PolicyContext",
    "RecipeRotation",
    "ShopPolicy",
    "VisitFeedback",
    "snap_mix_to_5ml",
]

# Static heuristic thresholds: keep a reserve buffer before spending cash on capacity expansion.
HEURISTIC_CAPACITY_GOLD_FLOOR = 2_400
HEURISTIC_ML_FILL_TRIGGER = 0.78
HEURISTIC_POTION_FILL_TRIGGER = 0.75

# Analytics heuristic constants: GP/V hill-climb step, price bounds, and rotation cadence.
ANALYTICS_PRICE_STEP_GOLD = 4
ANALYTICS_MIN_PRICE_GOLD = 28
ANALYTICS_MAX_PRICE_GOLD = 165
ANALYTICS_UNIT_COST_FLOOR_GOLD = 20
ANALYTICS_HILL_CLIMB_INTERVAL = 12
ANALYTICS_ROTATION_INTERVAL = 24
ANALYTICS_EWMA_FAST = 0.22
ANALYTICS_EWMA_SLOW = 0.05
ANALYTICS_DRIFT_GAP = 0.14
ANALYTICS_CAPACITY_GOLD_FLOOR = 1_800

# 27-point deterministic barycentric simplex probe lattice (vertices, midpoints, quarter-edges, faces, center).
SIMPLEX_PROBE_LATTICE: tuple[tuple[int, int, int, int], ...] = (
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
    (75, 25, 0, 0),
    (75, 0, 25, 0),
    (75, 0, 0, 25),
    (25, 75, 0, 0),
    (0, 75, 25, 0),
    (0, 75, 0, 25),
    (25, 0, 75, 0),
    (0, 25, 75, 0),
    (0, 0, 75, 25),
    (25, 0, 0, 75),
    (0, 25, 0, 75),
    (0, 0, 25, 75),
    (35, 35, 30, 0),
    (35, 35, 0, 30),
    (35, 0, 35, 30),
    (0, 35, 35, 30),
    (25, 25, 25, 25),
)


def snap_mix_to_5ml(weights: tuple[float, float, float, float]) -> PotionMix:
    """Project four nonnegative channel weights onto the integer 100 ml simplex on a 5 ml grid."""
    clipped = [max(0.0, float(w)) for w in weights]
    total = sum(clipped)
    if total <= 1e-9:
        return PotionMix(25, 25, 25, 25)
    # 20 units of 5 ml each sum to 100 ml (Hamilton / largest-remainder apportionment).
    exact_units = [20.0 * w / total for w in clipped]
    floors = [int(u) for u in exact_units]
    remainder = 20 - sum(floors)
    order = sorted(range(4), key=lambda i: exact_units[i] - floors[i], reverse=True)
    for idx in range(remainder):
        floors[order[idx]] += 1
    return PotionMix(floors[0] * 5, floors[1] * 5, floors[2] * 5, floors[3] * 5)


@dataclass(frozen=True)
class PolicyContext:
    calendar: CalendarTime
    event: WorldEvent
    snapshot: LedgerSnapshot
    recipes: list[PotionRecipe]
    reputation: dict[AdventurerClass, float]
    trailing_class_visits: dict[AdventurerClass, float]


@dataclass(frozen=True)
class BarrelOrder:
    offer: BarrelOffer
    quantity: int


@dataclass(frozen=True)
class BrewOrder:
    sku: str
    quantity: int


@dataclass(frozen=True)
class CapacityOrder:
    potion_units: int
    ml_units: int


@dataclass(frozen=True)
class RecipeRotation:
    retire_sku: str
    new_recipe: PotionRecipe


@dataclass(frozen=True)
class VisitFeedback:
    tick: int
    season: int
    day_index: int
    hour: int
    event: WorldEvent
    character_class: AdventurerClass
    level: int
    sku: str
    mix: tuple[int, int, int, int]
    price_gold: int
    class_reputation: float
    in_stock: bool
    purchased: bool
    gold_paid: int
    shelf_offers: tuple[tuple[str, tuple[int, int, int, int], int, bool], ...] = ()


class ShopPolicy(Protocol):
    name: str

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]: ...

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]: ...

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]: ...

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder: ...


@runtime_checkable
class AdaptiveShopPolicy(ShopPolicy, Protocol):
    """Extended policy interface for online recipe discovery, telemetry updates, and shadow scoring."""

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]: ...

    def observe_tick(self, observations: list[VisitFeedback]) -> None: ...

    def predict_visit_proba(self, obs: VisitFeedback) -> float: ...


class ManualPolicy:
    """No-op autonomous policy so human storefront users control barrels, brewing, and pricing."""

    name = "manual"

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        return {}

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        return []

    def choose_bottling(self, ctx: PolicyContext) -> list[BrewOrder]:
        return []

    def choose_capacity_upgrade(self, ctx: PolicyContext) -> CapacityOrder:
        return CapacityOrder(potion_units=0, ml_units=0)


class HeuristicPolicy:
    """Deterministic baseline using static prices and balanced channel restocking."""

    name = "heuristic"

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        return {recipe.sku: 62 for recipe in ctx.recipes if recipe.active}

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        remaining_gold = ctx.snapshot.gold
        remaining_ml = ctx.snapshot.ml_capacity - ctx.snapshot.total_ml
        if remaining_gold < 85 or remaining_ml < 500:
            return []

        channel_order = sorted(CHANNELS, key=lambda ch: ctx.snapshot.liquid_ml[ch])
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
        if not active:
            return []

        free_slots = ctx.snapshot.potion_capacity - ctx.snapshot.total_potions
        if free_slots <= 0:
            return []

        available_ml: dict[Channel, int] = dict(ctx.snapshot.liquid_ml)
        stock = {r.sku: ctx.snapshot.potion_inventory.get(r.sku, 0) for r in active}
        planned: dict[str, int] = {r.sku: 0 for r in active}

        while free_slots > 0:
            progressed = False
            for recipe in sorted(active, key=lambda r: stock[r.sku] + planned[r.sku]):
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
        if ctx.snapshot.gold < HEURISTIC_CAPACITY_GOLD_FLOOR:
            return CapacityOrder(potion_units=0, ml_units=0)
        potion_util = ctx.snapshot.total_potions / max(1, ctx.snapshot.potion_capacity)
        ml_util = ctx.snapshot.total_ml / max(1, ctx.snapshot.ml_capacity)
        if potion_util >= HEURISTIC_POTION_FILL_TRIGGER and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 1_200:
            return CapacityOrder(potion_units=1, ml_units=0)
        if ml_util >= HEURISTIC_ML_FILL_TRIGGER and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 1_200:
            return CapacityOrder(potion_units=0, ml_units=1)
        return CapacityOrder(potion_units=0, ml_units=0)


class AnalyticsHeuristicPolicy:
    """Operations Research and data analytics baseline without ML or neural networks.

    Combines hill climbing on gross profit per visit (GP/V), fast and slow EWMA drift
    tracking, staged clearance markdowns, three simplex rotation modes (barycenter,
    +/-15 ml coordinate transfer, and barycentric lattice probe), and empirical (s, S)
    bottling with BOM MRP barrel orders.
    """

    name = "analytics_heuristic"

    def __init__(self) -> None:
        self.sku_prices: dict[str, int] = {}
        self.sku_direction: dict[str, int] = {}
        self.sku_prev_gpv: dict[str, float] = {}
        self.sku_window: dict[str, deque[tuple[bool, float]]] = {}
        self.sku_sales_tick: dict[str, int] = {}
        self.class_fast_ewma: dict[AdventurerClass, float] = dict.fromkeys(ADVENTURER_CLASSES, 0.35)
        self.class_slow_ewma: dict[AdventurerClass, float] = dict.fromkeys(ADVENTURER_CLASSES, 0.35)
        self.class_buy_mixes: dict[AdventurerClass, deque[tuple[tuple[int, int, int, int], float]]] = {
            cls: deque(maxlen=24) for cls in ADVENTURER_CLASSES
        }
        self.class_rejected_mixes: dict[AdventurerClass, deque[tuple[int, int, int, int]]] = {
            cls: deque(maxlen=40) for cls in ADVENTURER_CLASSES
        }
        self.class_sku_sales: dict[AdventurerClass, dict[str, int]] = {
            cls: {} for cls in ADVENTURER_CLASSES
        }
        self.class_probe_cursor: dict[AdventurerClass, int] = {
            cls: (idx * 4) % len(SIMPLEX_PROBE_LATTICE) for idx, cls in enumerate(ADVENTURER_CLASSES)
        }
        self.class_coord_cursor: dict[AdventurerClass, int] = dict.fromkeys(ADVENTURER_CLASSES, 0)
        self.class_visits_recent: dict[AdventurerClass, deque[bool]] = {
            cls: deque(maxlen=30) for cls in ADVENTURER_CLASSES
        }
        self.sku_demand_ticks: dict[str, deque[int]] = {}
        self.pending_retire_sku: str | None = None
        self.pending_retire_since: int = -1
        self.rotation_counter = 0
        self.last_rotation_tick = -ANALYTICS_ROTATION_INTERVAL

    def predict_visit_proba(self, obs: VisitFeedback) -> float:
        # Data-analytics probability forecast: class fast EWMA adjusted linearly for price vs. 65g.
        base = self.class_fast_ewma.get(obs.character_class, 0.35)
        price_adj = max(0.05, min(0.95, base - 0.004 * (obs.price_gold - 65.0)))
        return float(price_adj)

    def observe_tick(self, observations: list[VisitFeedback]) -> None:
        sku_sold_this_tick: dict[str, int] = {}
        for obs in observations:
            # Skip out-of-stock censoring so empty shelves never corrupt conversion estimates.
            if not obs.in_stock and not obs.purchased:
                continue
            bought = 1.0 if obs.purchased else 0.0
            cls = obs.character_class
            self.class_fast_ewma[cls] = (
                ANALYTICS_EWMA_FAST * bought + (1.0 - ANALYTICS_EWMA_FAST) * self.class_fast_ewma[cls]
            )
            self.class_slow_ewma[cls] = (
                ANALYTICS_EWMA_SLOW * bought + (1.0 - ANALYTICS_EWMA_SLOW) * self.class_slow_ewma[cls]
            )
            self.class_visits_recent[cls].append(obs.purchased)

            bucket = self.sku_window.setdefault(obs.sku, deque(maxlen=24))
            gp = max(0.0, float(obs.gold_paid - ANALYTICS_UNIT_COST_FLOOR_GOLD)) if obs.purchased else 0.0
            bucket.append((obs.purchased, gp))
            if obs.purchased:
                self.sku_sales_tick[obs.sku] = obs.tick
                sku_sold_this_tick[obs.sku] = sku_sold_this_tick.get(obs.sku, 0) + 1
                self.class_buy_mixes[cls].append((obs.mix, max(1.0, gp)))
                self.class_sku_sales[cls][obs.sku] = self.class_sku_sales[cls].get(obs.sku, 0) + 1
            else:
                for _, mix, _, stocked in obs.shelf_offers:
                    if stocked:
                        self.class_rejected_mixes[cls].append(mix)

        for sku in list(self.sku_window.keys()):
            hist = self.sku_demand_ticks.setdefault(sku, deque(maxlen=24))
            hist.append(sku_sold_this_tick.get(sku, 0))

    def choose_catalog_prices(self, ctx: PolicyContext) -> dict[str, int]:
        prices: dict[str, int] = {}
        tick = ctx.calendar.tick
        for recipe in ctx.recipes:
            if not recipe.active:
                continue
            current = self.sku_prices.get(recipe.sku, recipe.price_gold)
            bucket = self.sku_window.get(recipe.sku)
            on_hand = ctx.snapshot.potion_inventory.get(recipe.sku, 0)
            last_sale = self.sku_sales_tick.get(recipe.sku, 0)
            stale_ticks = tick - last_sale

            # Clearance markdown when queued for retirement or sitting idle to recover cash before rotation.
            if recipe.sku == self.pending_retire_sku and on_hand > 0:
                prices[recipe.sku] = ANALYTICS_UNIT_COST_FLOOR_GOLD + 4
                continue
            if on_hand > 0 and stale_ticks >= 36:
                markdown_price = max(ANALYTICS_UNIT_COST_FLOOR_GOLD + 6, round(current * 0.78))
                self.sku_prices[recipe.sku] = markdown_price
                prices[recipe.sku] = markdown_price
                continue

            if tick > 0 and tick % ANALYTICS_HILL_CLIMB_INTERVAL == 0 and bucket and len(bucket) >= 6:
                gpv = sum(gp for _, gp in bucket) / len(bucket)
                prev_gpv = self.sku_prev_gpv.get(recipe.sku, gpv)
                direction = self.sku_direction.get(recipe.sku, 1)
                if gpv < prev_gpv - 0.5:
                    direction = -direction
                next_price = max(
                    ANALYTICS_MIN_PRICE_GOLD,
                    min(ANALYTICS_MAX_PRICE_GOLD, current + direction * ANALYTICS_PRICE_STEP_GOLD),
                )
                self.sku_direction[recipe.sku] = direction
                self.sku_prev_gpv[recipe.sku] = gpv
                self.sku_prices[recipe.sku] = next_price
                prices[recipe.sku] = next_price
            else:
                self.sku_prices[recipe.sku] = current
                prices[recipe.sku] = current
        return prices

    def choose_recipe_rotation(self, ctx: PolicyContext) -> list[RecipeRotation]:
        tick = ctx.calendar.tick
        # Bootstrap solvency guard: let initial 100g cash turn over before rotating catalog slots.
        if tick < 24 or (ctx.snapshot.gold < 260 and ctx.snapshot.total_ml < 1_000):
            return []
        if tick - self.last_rotation_tick < ANALYTICS_ROTATION_INTERVAL:
            return []
        active = [r for r in ctx.recipes if r.active]
        if len(active) < 6:
            return []

        # Pick the most under-served or drifting adventurer class to target next.
        target_cls = min(
            ADVENTURER_CLASSES,
            key=lambda c: (
                self.class_fast_ewma[c] - max(0.0, self.class_slow_ewma[c] - self.class_fast_ewma[c]),
                sum(1 for b in self.class_visits_recent[c] if b),
            ),
        )
        drift_drop = self.class_slow_ewma[target_cls] - self.class_fast_ewma[target_cls]
        recent_buys = sum(1 for b in self.class_visits_recent[target_cls] if b)
        recent_n = len(self.class_visits_recent[target_cls])
        conv = recent_buys / max(1, recent_n)
        if conv >= 0.45 and drift_drop < ANALYTICS_DRIFT_GAP:
            self.pending_retire_sku = None
            return []

        # Protect each healthy class's top-selling active SKU from accidental eviction.
        protected_skus: set[str] = set()
        active_sku_set = {r.sku for r in active}
        for cls in ADVENTURER_CLASSES:
            if cls == target_cls:
                continue
            cls_conv = sum(1 for b in self.class_visits_recent[cls] if b) / max(
                1, len(self.class_visits_recent[cls])
            )
            if cls_conv >= 0.30:
                sales = {s: cnt for s, cnt in self.class_sku_sales[cls].items() if s in active_sku_set}
                if sales:
                    protected_skus.add(max(sales, key=lambda s: sales[s]))

        # Retire the lowest GP/V unprotected active SKU (preferring empty shelves).
        def retire_score(r: PotionRecipe) -> tuple[int, float, int]:
            bucket = self.sku_window.get(r.sku)
            gpv = (sum(gp for _, gp in bucket) / len(bucket)) if bucket else 0.0
            inv = ctx.snapshot.potion_inventory.get(r.sku, 0)
            return (1 if r.sku in protected_skus else 0, gpv, inv)

        if self.pending_retire_sku in active_sku_set:
            outgoing = next(r for r in active if r.sku == self.pending_retire_sku)
        else:
            outgoing = min(active, key=retire_score)

        # Clearance-before-retire discipline: stop brewing & mark down until stock clears (<= 2) or 12 ticks elapse.
        outgoing_inv = ctx.snapshot.potion_inventory.get(outgoing.sku, 0)
        if outgoing_inv > 2:
            if self.pending_retire_sku != outgoing.sku:
                self.pending_retire_sku = outgoing.sku
                self.pending_retire_since = tick
                return []
            if tick - self.pending_retire_since < 12:
                return []

        self.pending_retire_sku = None
        active_mixes = [r.mix.as_tuple() for r in active if r.sku != outgoing.sku]

        # 3-mode simplex discovery: (1) barycenter of wins, (2) +/-15 ml coord move, (3) 27-pt lattice probe.
        candidate_mix: PotionMix | None = None
        buy_history = list(self.class_buy_mixes[target_cls])
        if drift_drop >= ANALYTICS_DRIFT_GAP:
            self.class_buy_mixes[target_cls].clear()
            self.class_rejected_mixes[target_cls].clear()
            self.class_sku_sales[target_cls].clear()
            buy_history = []

        if len(buy_history) >= 3 and conv >= 0.12:
            w_sum = [0.0, 0.0, 0.0, 0.0]
            for mix, weight in buy_history[-10:]:
                for i in range(4):
                    w_sum[i] += mix[i] * weight
            base = list(snap_mix_to_5ml((w_sum[0], w_sum[1], w_sum[2], w_sum[3])).as_tuple())
            step_idx = self.class_coord_cursor[target_cls]
            self.class_coord_cursor[target_cls] = (step_idx + 1) % 12
            src = step_idx // 3
            dst = (src + 1 + (step_idx % 3)) % 4
            if base[src] >= 15:
                base[src] -= 15
                base[dst] += 15
            cand = PotionMix(base[0], base[1], base[2], base[3])
            if all(l1_distance(cand.as_tuple(), m) >= 15 for m in active_mixes):
                candidate_mix = cand

        if candidate_mix is None:
            # Mode 3: pick the lattice probe farthest from recently rejected mixes for this class.
            rejected = list(self.class_rejected_mixes[target_cls])
            feasible = [
                probe
                for probe in SIMPLEX_PROBE_LATTICE
                if all(l1_distance(probe, m) >= 20 for m in active_mixes)
            ]
            if feasible:
                if rejected:
                    best_probe = max(
                        feasible,
                        key=lambda p: min(l1_distance(p, rej) for rej in rejected),
                    )
                else:
                    cursor = self.class_probe_cursor[target_cls]
                    best_probe = feasible[cursor % len(feasible)]
                    self.class_probe_cursor[target_cls] = (cursor + 1) % len(SIMPLEX_PROBE_LATTICE)
                candidate_mix = PotionMix(*best_probe)

        if candidate_mix is None:
            return []

        self.rotation_counter += 1
        self.last_rotation_tick = tick
        new_sku = f"ANL_{target_cls[:3].upper()}_{self.rotation_counter:03d}"
        new_recipe = PotionRecipe(
            sku=new_sku,
            name=f"{target_cls} Draft #{self.rotation_counter}",
            mix=candidate_mix,
            price_gold=58,
            active=True,
        )
        return [RecipeRotation(retire_sku=outgoing.sku, new_recipe=new_recipe)]

    def choose_barrels(self, ctx: PolicyContext, offers: list[BarrelOffer]) -> list[BarrelOrder]:
        remaining_gold = ctx.snapshot.gold
        remaining_ml = ctx.snapshot.ml_capacity - ctx.snapshot.total_ml
        if remaining_gold < 85 or remaining_ml < 500:
            return []

        # BOM MRP: compute channel demand weights from active catalog weighted by trailing SKU velocity.
        active = [r for r in ctx.recipes if r.active]
        channel_need: dict[Channel, float] = dict.fromkeys(CHANNELS, 100.0)
        for recipe in active:
            hist = self.sku_demand_ticks.get(recipe.sku)
            vel = (sum(hist) / max(1, len(hist))) if hist else 0.5
            weight = max(0.35, vel + 0.35)
            mix = recipe.mix.as_dict()
            for ch in CHANNELS:
                channel_need[ch] += mix[ch] * weight * 8.0

        # Prioritize channels with the lowest weeks-of-cover ratio (on_hand / need).
        channel_order = sorted(
            CHANNELS,
            key=lambda ch: ctx.snapshot.liquid_ml[ch] / max(1.0, channel_need[ch]),
        )
        orders: list[BarrelOrder] = []
        for ch in channel_order:
            if ctx.snapshot.liquid_ml[ch] >= channel_need[ch] * 1.4 and ctx.snapshot.total_ml > 2_000:
                continue
            candidates = [
                o
                for o in offers
                if o.channel == ch and o.price_gold <= remaining_gold and o.ml_per_barrel <= remaining_ml
            ]
            if not candidates:
                continue
            # Prefer bulk discount when solvent, dropping to SMALL barrels when cash is tight.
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

        # True demand-driven Newsvendor (s, S): size each SKU to 8 ticks of trailing demand + safety stock.
        targets: dict[str, int] = {}
        for recipe in active:
            if recipe.sku == self.pending_retire_sku:
                targets[recipe.sku] = 0
                continue
            hist = self.sku_demand_ticks.get(recipe.sku)
            vel = (sum(hist) / max(1, len(hist))) if hist else 0.4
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
            deficits = [
                r for r in active if stock[r.sku] + planned[r.sku] < targets[r.sku]
            ]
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
        if ctx.snapshot.gold < ANALYTICS_CAPACITY_GOLD_FLOOR:
            return CapacityOrder(potion_units=0, ml_units=0)
        # Only expand capacity when demand-driven Newsvendor targets approach current shelf limits.
        active = [r for r in ctx.recipes if r.active]
        demand_target = sum(
            min(30, max(3, round(((sum(self.sku_demand_ticks.get(r.sku, [])) / max(1, len(self.sku_demand_ticks.get(r.sku, [])))) if self.sku_demand_ticks.get(r.sku) else 0.4) * 8.0 + 3)))
            for r in active
        )
        if demand_target >= int(ctx.snapshot.potion_capacity * 0.85) and ctx.snapshot.gold >= CAPACITY_COST_GOLD + 1_200:
            return CapacityOrder(potion_units=1, ml_units=0)
        return CapacityOrder(potion_units=0, ml_units=0)
