"""Closed-loop tick engine connecting the D&D economy, SQLite ledger, Rey & Finn, and policies."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from apothecary.dogs import ShopDogsState
from apothecary.ledger import (
    COPPER_PER_GOLD,
    MS_PER_TICK,
    ApothecaryLedger,
    LedgerSnapshot,
    PotionRecipe,
)
from apothecary.policies import (
    AdaptiveShopPolicy,
    PolicyContext,
    ShopPolicy,
    VisitFeedback,
)
from apothecary.world import (
    ADVENTURER_CLASSES,
    DEFAULT_RECIPES,
    TICKS_PER_DAY,
    TICKS_PER_SEASON,
    AdventurerClass,
    BarrelOffer,
    CalendarTime,
    WorldEvent,
    calendar_for_tick,
    choose_sku_mnl,
    evaluate_offer,
    generate_barrel_offers,
    generate_tick_visitors,
    world_event_for_tick,
)

if TYPE_CHECKING:
    from apothecary.ml.registry import ShadowComparisonTracker

__all__ = [
    "ApothecarySimulator",
    "TickResult",
    "VisitObservation",
]

# Trailing window (1 full fantasy day = 12 ticks) used for decision-time traffic features.
TRAILING_WINDOW_TICKS = TICKS_PER_DAY


@dataclass(frozen=True)
class VisitObservation:
    tick: int
    season: int
    week: int
    day_index: int
    hour: int
    event: WorldEvent
    character_class: AdventurerClass
    level: int
    sku: str
    red: int
    green: int
    blue: int
    dark: int
    price_gold: int
    class_reputation: float
    trailing_class_visits: float
    in_stock: int
    purchased: int
    gold_paid: int


@dataclass(frozen=True)
class TickResult:
    tick: int
    calendar: CalendarTime
    event: WorldEvent
    visitors_count: int
    potions_sold: int
    revenue_gold: int
    stockouts: int
    dog_event: str
    snapshot: LedgerSnapshot


class ApothecarySimulator:
    """Runs deterministic fantasy shop ticks against an immutable ApothecaryLedger."""

    def __init__(
        self,
        *,
        ledger: ApothecaryLedger,
        policy: ShopPolicy,
        seed: int = 42,
        demand_shock_season: int | None = None,
        record_observations: bool = True,
        explore_price_noise: float = 0.0,
        seasonal_drift: bool = False,
        persist_bronze: bool = False,
        initial_recipes: Sequence[PotionRecipe] | None = None,
        shadow_policy: ShopPolicy | None = None,
        shadow_tracker: ShadowComparisonTracker | None = None,
        ticks_per_season: int = TICKS_PER_SEASON,
    ) -> None:
        self.ledger = ledger
        self.policy = policy
        self.seed = seed
        self.demand_shock_season = demand_shock_season
        self.record_observations = record_observations
        self.explore_price_noise = explore_price_noise
        self.seasonal_drift = seasonal_drift
        self.persist_bronze = persist_bronze
        self.initial_recipes: tuple[PotionRecipe, ...] = (
            tuple(initial_recipes) if initial_recipes is not None else DEFAULT_RECIPES
        )
        self.shadow_policy = shadow_policy
        self.shadow_tracker = shadow_tracker
        self.ticks_per_season = ticks_per_season

        self.current_tick = 0
        self.dogs = ShopDogsState()
        self.reputation: dict[AdventurerClass, float] = dict.fromkeys(ADVENTURER_CLASSES, 0.5)
        self.class_history: deque[dict[AdventurerClass, int]] = deque(maxlen=TRAILING_WINDOW_TICKS)
        self.visit_records: list[VisitObservation] = []
        self.last_barrel_offers: list[BarrelOffer] = []

        self.total_potions_sold = 0
        self.total_revenue_gold = 0
        self.total_stockouts = 0
        self.total_visits = 0
        self.total_rotations = 0
        self.total_writeoff_bottles = 0

        if not self.ledger.list_recipes():
            for recipe in self.initial_recipes:
                self.ledger.register_recipe(
                    recipe.sku,
                    recipe.name,
                    recipe.mix,
                    recipe.price_gold,
                    active=recipe.active,
                )

    def trailing_visits(self) -> dict[AdventurerClass, float]:
        totals: dict[AdventurerClass, float] = dict.fromkeys(ADVENTURER_CLASSES, 0.0)
        for bucket in self.class_history:
            for cls, count in bucket.items():
                totals[cls] += float(count)
        return totals

    def build_policy_context(self, tick: int) -> PolicyContext:
        return PolicyContext(
            calendar=calendar_for_tick(tick, ticks_per_season=self.ticks_per_season),
            event=world_event_for_tick(
                tick,
                seed=self.seed,
                demand_shock_season=self.demand_shock_season,
                ticks_per_season=self.ticks_per_season,
            ),
            snapshot=self.ledger.snapshot(),
            recipes=self.ledger.list_recipes(),
            reputation=dict(self.reputation),
            trailing_class_visits=self.trailing_visits(),
        )

    def step(self) -> TickResult:
        tick = self.current_tick
        cal = calendar_for_tick(tick, ticks_per_season=self.ticks_per_season)
        event = world_event_for_tick(
            tick,
            seed=self.seed,
            demand_shock_season=self.demand_shock_season,
            ticks_per_season=self.ticks_per_season,
        )
        tick_rng = np.random.default_rng(self.seed * 7919 + tick * 613 + 19)
        base_ts_ms = tick * MS_PER_TICK

        # 0. Immutable SKU catalog rotation for online adaptive policies (respecting the 6-SKU cap).
        champion_rotated = False
        if isinstance(self.policy, AdaptiveShopPolicy):
            rot_ctx = self.build_policy_context(tick)
            rotations = self.policy.choose_recipe_rotation(rot_ctx)
            for r_idx, rot in enumerate(rotations):
                existing = {r.sku: r for r in self.ledger.list_recipes()}
                if rot.retire_sku not in existing or not existing[rot.retire_sku].active:
                    continue
                retire_rec = existing[rot.retire_sku]
                # Write off leftover retired shelf bottles to COGS under GAAP so capacity stays open.
                snap_before = self.ledger.snapshot()
                leftover = snap_before.potion_inventory.get(retire_rec.sku, 0)
                if leftover > 0:
                    self.ledger.record_inventory_writeoff(
                        idempotency_key=f"sim:{self.seed}:writeoff:{tick}:{r_idx}:{retire_rec.sku}",
                        sku=retire_rec.sku,
                        quantity=leftover,
                        tick=tick,
                        virtual_ts_ms=base_ts_ms + 500 + r_idx * 50,
                        reason=f"Retired for {rot.new_recipe.sku}",
                    )
                    self.total_writeoff_bottles += leftover
                self.ledger.update_recipe_price(retire_rec.sku, retire_rec.price_gold, active=False)
                self.ledger.register_recipe(
                    rot.new_recipe.sku,
                    rot.new_recipe.name,
                    rot.new_recipe.mix,
                    rot.new_recipe.price_gold,
                    active=True,
                )
                champion_rotated = True
                self.total_rotations += 1

        # 1. Daily capacity upgrade opportunity on tick 0 of each game day (after day 0).
        if tick > 0 and tick % TICKS_PER_DAY == 0:
            cap_order = self.policy.choose_capacity_upgrade(self.build_policy_context(tick))
            if cap_order.potion_units > 0 or cap_order.ml_units > 0:
                self.ledger.record_capacity_upgrade(
                    idempotency_key=f"sim:{self.seed}:cap:{tick}",
                    potion_capacity_units=cap_order.potion_units,
                    ml_capacity_units=cap_order.ml_units,
                    tick=tick,
                    virtual_ts_ms=base_ts_ms + 1_000,
                )

        # 2. Alternating wholesale barrels (odd ticks, plus tick 0 bootstrap) and bottling (even ticks).
        if tick == 0 or tick % 2 == 1:
            offers = generate_barrel_offers(tick=tick, rng=tick_rng)
            self.last_barrel_offers = offers
            barrel_orders = self.policy.choose_barrels(self.build_policy_context(tick), offers)
            for idx, order in enumerate(barrel_orders):
                if order.quantity <= 0:
                    continue
                self.ledger.record_barrel_purchase(
                    idempotency_key=f"sim:{self.seed}:barrel:{tick}:{idx}:{order.offer.sku}",
                    channel=order.offer.channel,
                    ml_added=order.offer.ml_per_barrel * order.quantity,
                    total_cost=order.offer.price_gold * order.quantity,
                    tick=tick,
                    virtual_ts_ms=base_ts_ms + 2_000 + idx * 100,
                )

        if tick == 0 or tick % 2 == 0:
            brew_orders = self.policy.choose_bottling(self.build_policy_context(tick))
            for idx, brew in enumerate(brew_orders):
                if brew.quantity <= 0:
                    continue
                self.ledger.record_bottling(
                    idempotency_key=f"sim:{self.seed}:brew:{tick}:{idx}:{brew.sku}",
                    sku=brew.sku,
                    quantity=brew.quantity,
                    tick=tick,
                    virtual_ts_ms=base_ts_ms + 4_000 + idx * 100,
                )

        # 3. Dynamic catalog pricing update before customers enter (+ shadow Challenger comparison).
        price_ctx = self.build_policy_context(tick)
        current_prices = {recipe.sku: recipe.price_gold for recipe in price_ctx.recipes}
        price_updates = self.policy.choose_catalog_prices(price_ctx)
        if self.shadow_policy is not None and self.shadow_tracker is not None:
            self.shadow_tracker.compare_decisions(
                tick=tick,
                ctx=price_ctx,
                champion_prices=price_updates,
                challenger=self.shadow_policy,
                champion_rotated=champion_rotated,
            )

        for sku, price in price_updates.items():
            adjusted = price
            if self.explore_price_noise > 0.0:
                delta = round(float(tick_rng.normal(0.0, self.explore_price_noise)))
                adjusted = max(25, min(200, price + delta))
            if current_prices.get(sku) != adjusted:
                self.ledger.update_recipe_price(sku, adjusted)

        # 4. Customer arrivals, Rey & Finn greetings, and atomic checkout.
        visitors = generate_tick_visitors(
            tick=tick,
            seed=self.seed,
            reputation=self.reputation,
            demand_shock_season=self.demand_shock_season,
            ticks_per_season=self.ticks_per_season,
        )
        active_recipes: list[PotionRecipe] = self.ledger.list_recipes(active_only=True)
        trailing = self.trailing_visits()

        tick_sold = 0
        tick_rev = 0
        tick_stockouts = 0
        tick_class_counts: dict[AdventurerClass, int] = dict.fromkeys(ADVENTURER_CLASSES, 0)
        tick_feedback: list[VisitFeedback] = []
        dog_message = self.dogs.recent_events[0]

        for v_idx, visitor in enumerate(visitors):
            tick_class_counts[visitor.character_class] += 1
            visit_ts_ms = base_ts_ms + 10_000 + v_idx * 45_000
            if v_idx == 0 or visitor.has_companion_dog:
                dog_res = self.dogs.greet_visitor(
                    visitor_name=visitor.name,
                    character_class=visitor.character_class,
                    has_companion_dog=visitor.has_companion_dog,
                    companion_dog_size=visitor.companion_dog_size,
                    tick=tick,
                )
                dog_message = dog_res.message

            if not active_recipes:
                continue

            snap_now = self.ledger.snapshot()
            cls_rep = self.reputation[visitor.character_class]

            if self.seasonal_drift:
                best_recipe, eval_res, wants_to_buy = choose_sku_mnl(
                    visitor,
                    active_recipes,
                    season=cal.season,
                    event=event,
                    class_reputation=cls_rep,
                    rng=tick_rng,
                )
            else:
                best_recipe = max(
                    active_recipes,
                    key=lambda r: evaluate_offer(visitor, r, event=event, class_reputation=cls_rep).buy_probability,
                )
                eval_res = evaluate_offer(visitor, best_recipe, event=event, class_reputation=cls_rep)
                wants_to_buy = bool(float(tick_rng.random()) < eval_res.buy_probability)

            on_hand = snap_now.potion_inventory.get(best_recipe.sku, 0)
            purchased = 0
            gold_paid = 0
            qty_desired = 0
            if wants_to_buy:
                qty_desired = (
                    2 if (visitor.level >= 12 and on_hand >= 2 and eval_res.buy_probability > 0.72) else 1
                )
                if on_hand > 0:
                    cart_id = self.ledger.create_cart(
                        customer_name=visitor.name,
                        character_class=visitor.character_class,
                        level=visitor.level,
                        tick=tick,
                    )
                    self.ledger.set_cart_item(cart_id=cart_id, sku=best_recipe.sku, quantity=qty_desired)
                    checkout = self.ledger.checkout_cart(
                        cart_id=cart_id,
                        idempotency_key=f"sim:{self.seed}:checkout:{tick}:{v_idx}",
                        payment="gold_pouch",
                        tick=tick,
                        virtual_ts_ms=visit_ts_ms,
                    )
                    purchased = checkout.total_potions_bought
                    gold_paid = checkout.total_gold_paid
                    tick_sold += purchased
                    tick_rev += gold_paid
                    value_signal = float(
                        np.clip((eval_res.reservation_price - best_recipe.price_gold) / 40.0, -0.5, 1.0)
                    )
                    self.reputation[visitor.character_class] = float(
                        np.clip(cls_rep + 0.015 + 0.01 * value_signal, 0.05, 1.0)
                    )
                else:
                    tick_stockouts += 1
                    self.reputation[visitor.character_class] = float(np.clip(cls_rep - 0.025, 0.05, 1.0))

                if self.persist_bronze:
                    est_unit_cost = (
                        snap_now.potion_cost_copper.get(best_recipe.sku, 0) // max(1, on_hand)
                        if on_hand > 0
                        else 18 * COPPER_PER_GOLD
                    )
                    self.ledger.record_demand_event(
                        virtual_ts_ms=visit_ts_ms,
                        tick=tick,
                        sku=best_recipe.sku,
                        character_class=visitor.character_class,
                        qty_demanded=qty_desired,
                        qty_fulfilled=purchased,
                        unit_price_gold=best_recipe.price_gold,
                        est_unit_cost_copper=est_unit_cost,
                    )

            shelf_offers = tuple(
                (r.sku, r.mix.as_tuple(), r.price_gold, snap_now.potion_inventory.get(r.sku, 0) > 0)
                for r in active_recipes
            )
            fb = VisitFeedback(
                tick=tick,
                season=cal.season,
                day_index=cal.day_index,
                hour=cal.hour,
                event=event,
                character_class=visitor.character_class,
                level=visitor.level,
                sku=best_recipe.sku,
                mix=best_recipe.mix.as_tuple(),
                price_gold=best_recipe.price_gold,
                class_reputation=cls_rep,
                in_stock=on_hand > 0,
                purchased=purchased > 0,
                gold_paid=gold_paid,
                shelf_offers=shelf_offers,
            )
            tick_feedback.append(fb)

            if self.persist_bronze:
                pred_prob = (
                    self.policy.predict_visit_proba(fb)
                    if isinstance(self.policy, AdaptiveShopPolicy)
                    else 0.5
                )
                self.ledger.record_visit_event(
                    virtual_ts_ms=visit_ts_ms,
                    tick=tick,
                    season=cal.season,
                    week=cal.week,
                    day_index=cal.day_index,
                    hour=cal.hour,
                    event=event,
                    character_class=visitor.character_class,
                    level=visitor.level,
                    sku=best_recipe.sku,
                    red=best_recipe.mix.red,
                    green=best_recipe.mix.green,
                    blue=best_recipe.mix.blue,
                    dark=best_recipe.mix.dark,
                    price_gold=best_recipe.price_gold,
                    class_reputation=cls_rep,
                    trailing_class_visits=trailing[visitor.character_class],
                    in_stock=1 if on_hand > 0 else 0,
                    purchased=1 if purchased > 0 else 0,
                    gold_paid=gold_paid,
                    predicted_buy_prob=float(pred_prob),
                    active_policy_id=self.policy.name,
                )

            if self.record_observations:
                self.visit_records.append(
                    VisitObservation(
                        tick=tick,
                        season=cal.season,
                        week=cal.week,
                        day_index=cal.day_index,
                        hour=cal.hour,
                        event=event,
                        character_class=visitor.character_class,
                        level=visitor.level,
                        sku=best_recipe.sku,
                        red=best_recipe.mix.red,
                        green=best_recipe.mix.green,
                        blue=best_recipe.mix.blue,
                        dark=best_recipe.mix.dark,
                        price_gold=best_recipe.price_gold,
                        class_reputation=cls_rep,
                        trailing_class_visits=trailing[visitor.character_class],
                        in_stock=1 if on_hand > 0 else 0,
                        purchased=1 if purchased > 0 else 0,
                        gold_paid=gold_paid,
                    )
                )

        # 5. Online learning updates & prequential shadow-mode scoring.
        if self.shadow_policy is not None and self.shadow_tracker is not None:
            self.shadow_tracker.score_observations(
                champion=self.policy,
                challenger=self.shadow_policy,
                observations=tick_feedback,
            )
            if isinstance(self.shadow_policy, AdaptiveShopPolicy):
                self.shadow_policy.observe_tick(tick_feedback)
        if isinstance(self.policy, AdaptiveShopPolicy):
            self.policy.observe_tick(tick_feedback)

        self.class_history.append(tick_class_counts)
        self.total_potions_sold += tick_sold
        self.total_revenue_gold += tick_rev
        self.total_stockouts += tick_stockouts
        self.total_visits += len(visitors)
        self.current_tick += 1

        return TickResult(
            tick=tick,
            calendar=cal,
            event=event,
            visitors_count=len(visitors),
            potions_sold=tick_sold,
            revenue_gold=tick_rev,
            stockouts=tick_stockouts,
            dog_event=dog_message,
            snapshot=self.ledger.snapshot(),
        )

    def step_many(self, ticks: int) -> list[TickResult]:
        return [self.step() for _ in range(ticks)]

    def reset(self) -> None:
        self.ledger.reset()
        self.current_tick = 0
        self.dogs = ShopDogsState()
        self.reputation = dict.fromkeys(ADVENTURER_CLASSES, 0.5)
        self.class_history.clear()
        self.visit_records.clear()
        self.last_barrel_offers.clear()
        self.total_potions_sold = 0
        self.total_revenue_gold = 0
        self.total_stockouts = 0
        self.total_visits = 0
        self.total_rotations = 0
        self.total_writeoff_bottles = 0
        for recipe in self.initial_recipes:
            self.ledger.register_recipe(
                recipe.sku,
                recipe.name,
                recipe.mix,
                recipe.price_gold,
                active=recipe.active,
            )
