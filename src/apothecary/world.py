"""Deterministic fantasy calendar modeled on D&D, adventurer demand curves, and wholesale barrel market."""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from apothecary.ledger import Channel, PotionMix, PotionRecipe

__all__ = [
    "ADVENTURER_CLASSES",
    "CLASS_ARCHETYPE",
    "COLD_START_SIMPLEX_RECIPES",
    "DEFAULT_RECIPES",
    "PURIST_L1_CUTOFF",
    "SEASONAL_CLASS_PREFERENCES",
    "TICKS_PER_DAY",
    "TICKS_PER_SEASON",
    "TICKS_PER_WEEK",
    "WEEKDAYS",
    "WORLD_EVENTS",
    "AdventurerClass",
    "AdventurerVisitor",
    "BarrelOffer",
    "CalendarTime",
    "ClassArchetype",
    "OfferEvaluation",
    "calendar_for_tick",
    "choose_sku_mnl",
    "circular_hour_affinity",
    "evaluate_offer",
    "evaluate_offer_seasonal",
    "generate_barrel_offers",
    "generate_tick_visitors",
    "l1_distance",
    "seasonal_preference",
    "world_event_for_tick",
]

AdventurerClass = Literal["Fighter", "Wizard", "Rogue", "Cleric", "Ranger", "Warlock"]
ClassArchetype = Literal["purist", "flexible"]
WorldEvent = Literal["calm", "goblin_raid", "arcane_faire", "frost_moon", "dragon_siege"]
CompanionDogSize = Literal["none", "small", "large"]

# Fantasy seven-day calendar with 12 two-hour ticks per day and 12 weeks per season.
WEEKDAYS: tuple[str, ...] = (
    "Edgeday",
    "Bloomday",
    "Arcanaday",
    "Hearthday",
    "Crownday",
    "Blesseday",
    "Soulday",
)
TICKS_PER_DAY = 12
DAYS_PER_WEEK = len(WEEKDAYS)
TICKS_PER_WEEK = TICKS_PER_DAY * DAYS_PER_WEEK
WEEKS_PER_SEASON = 12
TICKS_PER_SEASON = TICKS_PER_WEEK * WEEKS_PER_SEASON

ADVENTURER_CLASSES: tuple[AdventurerClass, ...] = (
    "Fighter",
    "Wizard",
    "Rogue",
    "Cleric",
    "Ranger",
    "Warlock",
)
WORLD_EVENTS: tuple[WorldEvent, ...] = (
    "calm",
    "goblin_raid",
    "arcane_faire",
    "frost_moon",
    "dragon_siege",
)

# Purists reject potions past the L1 tolerance cliff while Flexibles trade off match distance against price.
CLASS_ARCHETYPE: dict[AdventurerClass, ClassArchetype] = {
    "Fighter": "flexible",
    "Ranger": "flexible",
    "Rogue": "flexible",
    "Wizard": "purist",
    "Cleric": "purist",
    "Warlock": "purist",
}

# Maximum L1 distance (ml across R,G,B,D) a Purist accepts before rejecting regardless of discount.
PURIST_L1_CUTOFF = 40

# Ideal 4-channel [R, G, B, Dark] potion signatures per D&D class (stationary Season 1 reference).
CLASS_PREFERENCES: dict[AdventurerClass, tuple[int, int, int, int]] = {
    "Fighter": (100, 0, 0, 0),
    "Wizard": (0, 10, 75, 15),
    "Rogue": (15, 25, 0, 60),
    "Cleric": (50, 50, 0, 0),
    "Ranger": (0, 100, 0, 0),
    "Warlock": (15, 0, 20, 65),
}

# Four-season lore-coherent preference shifts on the 5 ml simplex (L1 jumps of 40..120 ml each season).
SEASONAL_CLASS_PREFERENCES: dict[int, dict[AdventurerClass, tuple[int, int, int, int]]] = {
    1: {
        "Fighter": (100, 0, 0, 0),
        "Ranger": (0, 100, 0, 0),
        "Rogue": (15, 25, 0, 60),
        "Wizard": (0, 10, 75, 15),
        "Cleric": (50, 50, 0, 0),
        "Warlock": (15, 0, 20, 65),
    },
    2: {
        "Fighter": (75, 0, 25, 0),
        "Ranger": (35, 55, 10, 0),
        "Rogue": (0, 50, 10, 40),
        "Wizard": (20, 0, 60, 20),
        "Cleric": (75, 15, 10, 0),
        "Warlock": (35, 0, 5, 60),
    },
    3: {
        "Fighter": (50, 35, 0, 15),
        "Ranger": (0, 60, 0, 40),
        "Rogue": (10, 10, 20, 60),
        "Wizard": (0, 25, 45, 30),
        "Cleric": (35, 45, 20, 0),
        "Warlock": (0, 15, 35, 50),
    },
    4: {
        "Fighter": (60, 0, 40, 0),
        "Ranger": (25, 40, 35, 0),
        "Rogue": (0, 0, 45, 55),
        "Wizard": (0, 0, 85, 15),
        "Cleric": (40, 20, 40, 0),
        "Warlock": (10, 0, 10, 80),
    },
}

# Peak weekday indices (0..6) and preferred hour centers (0..22) driving class seasonality.
CLASS_PEAK_DAYS: dict[AdventurerClass, tuple[int, int]] = {
    "Fighter": (0, 4),
    "Wizard": (2, 6),
    "Rogue": (0, 4),
    "Cleric": (3, 5),
    "Ranger": (1, 3),
    "Warlock": (5, 6),
}
CLASS_PEAK_HOUR: dict[AdventurerClass, int] = {
    "Fighter": 12,
    "Wizard": 20,
    "Rogue": 22,
    "Cleric": 10,
    "Ranger": 8,
    "Warlock": 22,
}

# Base gold reservation scale per class.
CLASS_BASE_WTP: dict[AdventurerClass, float] = {
    "Fighter": 66.0,
    "Wizard": 78.0,
    "Rogue": 68.0,
    "Cleric": 72.0,
    "Ranger": 62.0,
    "Warlock": 74.0,
}

# Event multipliers on arrival intensity and willingness to pay.
EVENT_CLASS_BOOST: dict[WorldEvent, dict[AdventurerClass, float]] = {
    "calm": {},
    "goblin_raid": {"Fighter": 1.65, "Cleric": 1.45, "Ranger": 1.25},
    "arcane_faire": {"Wizard": 1.75, "Warlock": 1.50},
    "frost_moon": {"Rogue": 1.65, "Ranger": 1.40, "Wizard": 1.20},
    "dragon_siege": {"Fighter": 2.10, "Cleric": 1.85, "Wizard": 1.40, "Warlock": 1.30},
}

# Six balanced starter SKUs aligning with Season 1 class preferences (respecting the 6-SKU catalog cap).
DEFAULT_RECIPES: tuple[PotionRecipe, ...] = (
    PotionRecipe("CRIMSON_VIGOR", "Crimson Vigor", PotionMix(100, 0, 0, 0), 65, True),
    PotionRecipe("ARCANE_SPARK", "Arcane Spark", PotionMix(0, 10, 75, 15), 75, True),
    PotionRecipe("SHADOW_STEP", "Shadowstep Venom", PotionMix(15, 25, 0, 60), 70, True),
    PotionRecipe("HEARTH_BALM", "Hearthside Balm", PotionMix(50, 50, 0, 0), 68, True),
    PotionRecipe("WILDWOOD_TONIC", "Wildwood Tonic", PotionMix(0, 100, 0, 0), 62, True),
    PotionRecipe("ELDRITCH_PACT", "Eldritch Pact", PotionMix(15, 0, 20, 65), 72, True),
)

# Neutral simplex starter recipes used for blind cold-start online adaptation benchmarks.
COLD_START_SIMPLEX_RECIPES: tuple[PotionRecipe, ...] = (
    PotionRecipe("SIMPLEX_RED", "Pure Crimson", PotionMix(100, 0, 0, 0), 58, True),
    PotionRecipe("SIMPLEX_GREEN", "Pure Verdant", PotionMix(0, 100, 0, 0), 58, True),
    PotionRecipe("SIMPLEX_BLUE", "Pure Cerulean", PotionMix(0, 0, 100, 0), 58, True),
    PotionRecipe("SIMPLEX_DARK", "Pure Umbral", PotionMix(0, 0, 0, 100), 58, True),
    PotionRecipe("SIMPLEX_RG", "Amber Infusion", PotionMix(50, 50, 0, 0), 58, True),
    PotionRecipe("SIMPLEX_QUAD", "Prismatic Blend", PotionMix(25, 25, 25, 25), 58, True),
)

ADVENTURER_FIRST_NAMES: tuple[str, ...] = (
    "Lyra",
    "Garrick",
    "Talia",
    "Bram",
    "Seraphina",
    "Kael",
    "Mireille",
    "Orin",
    "Nyx",
    "Rowan",
    "Vey",
    "Pip",
    "Cassian",
    "Freya",
    "Dorian",
    "Sable",
)
ADVENTURER_TITLES: tuple[str, ...] = (
    "Ironshield",
    "Starweaver",
    "Quickblade",
    "Dawnbringer",
    "Mossrunner",
    "Lutesong",
    "Ashford",
    "Nightbreeze",
    "Thornwood",
    "Brightspark",
)

# Softmax / logistic price sensitivity scale in gold units.
PRICE_TEMPERATURE_GOLD = 12.0

# Wholesale barrel tiers (ml per barrel, base price per barrel by size).
BARREL_TIERS: tuple[tuple[str, int, int], ...] = (
    ("SMALL", 500, 95),
    ("MEDIUM", 2_500, 390),
    ("LARGE", 10_000, 1_250),
)
CHANNEL_PRICE_MULT: dict[Channel, float] = {
    "red": 0.95,
    "green": 1.00,
    "blue": 1.08,
    "dark": 1.18,
}


@dataclass(frozen=True)
class CalendarTime:
    tick: int
    season: int
    week: int
    day_index: int
    weekday: str
    hour: int


@dataclass(frozen=True)
class AdventurerVisitor:
    name: str
    character_class: AdventurerClass
    level: int
    has_companion_dog: bool
    companion_dog_size: CompanionDogSize


@dataclass(frozen=True)
class OfferEvaluation:
    utility_match: float
    reservation_price: float
    buy_probability: float


@dataclass(frozen=True)
class BarrelOffer:
    sku: str
    channel: Channel
    ml_per_barrel: int
    price_gold: int
    quantity_available: int


def calendar_for_tick(tick: int, *, ticks_per_season: int = TICKS_PER_SEASON) -> CalendarTime:
    if tick < 0:
        raise ValueError("tick must be non-negative")
    season = tick // ticks_per_season + 1
    in_season = tick % ticks_per_season
    week = in_season // TICKS_PER_WEEK + 1
    in_week = in_season % TICKS_PER_WEEK
    day_index = in_week // TICKS_PER_DAY
    hour = (in_week % TICKS_PER_DAY) * 2
    return CalendarTime(
        tick=tick,
        season=season,
        week=week,
        day_index=day_index,
        weekday=WEEKDAYS[day_index],
        hour=hour,
    )


def world_event_for_tick(
    tick: int,
    *,
    seed: int,
    demand_shock_season: int | None = None,
    ticks_per_season: int = TICKS_PER_SEASON,
) -> WorldEvent:
    cal = calendar_for_tick(tick, ticks_per_season=ticks_per_season)
    # Stress-test regime: odd weeks of the shock season experience a Dragon Siege demand surge.
    if demand_shock_season is not None and cal.season == demand_shock_season and cal.week % 2 == 1:
        return "dragon_siege"

    # World events persist across a full 24-hour game day (12 ticks).
    day_number = tick // TICKS_PER_DAY
    rng = np.random.default_rng(seed * 10_007 + day_number * 97 + 13)
    draw = float(rng.random())
    if draw < 0.62:
        return "calm"
    if draw < 0.76:
        return "goblin_raid"
    if draw < 0.89:
        return "arcane_faire"
    return "frost_moon"


def circular_hour_affinity(hour: int, peak_hour: int) -> float:
    diff = abs(hour - peak_hour)
    wrapped = min(diff, 24 - diff)
    return 0.55 + 0.45 * math.cos(math.pi * wrapped / 12.0)


def generate_tick_visitors(
    *,
    tick: int,
    seed: int,
    reputation: dict[AdventurerClass, float],
    demand_shock_season: int | None = None,
    ticks_per_season: int = TICKS_PER_SEASON,
) -> list[AdventurerVisitor]:
    cal = calendar_for_tick(tick, ticks_per_season=ticks_per_season)
    event = world_event_for_tick(
        tick,
        seed=seed,
        demand_shock_season=demand_shock_season,
        ticks_per_season=ticks_per_season,
    )
    rng = np.random.default_rng(seed * 100_003 + tick * 313 + 7)

    class_weights: list[float] = []
    for cls in ADVENTURER_CLASSES:
        day_boost = 1.45 if cal.day_index in CLASS_PEAK_DAYS[cls] else 0.90
        hour_boost = circular_hour_affinity(cal.hour, CLASS_PEAK_HOUR[cls])
        event_boost = EVENT_CLASS_BOOST[event].get(cls, 1.0)
        rep_boost = 0.65 + 0.85 * float(np.clip(reputation.get(cls, 0.5), 0.0, 1.0))
        class_weights.append(day_boost * hour_boost * event_boost * rep_boost)

    total_weight = sum(class_weights)
    probs = np.array(class_weights, dtype=np.float64) / total_weight

    # Expected 3 to 7 visitors per tick scaled by average reputation and active event pressure.
    base_rate = 3.2 + 2.4 * (total_weight / len(ADVENTURER_CLASSES))
    n_visitors = max(1, min(10, int(rng.poisson(base_rate))))

    visitors: list[AdventurerVisitor] = []
    for _ in range(n_visitors):
        cls_idx = int(rng.choice(len(ADVENTURER_CLASSES), p=probs))
        cls = ADVENTURER_CLASSES[cls_idx]
        first = ADVENTURER_FIRST_NAMES[int(rng.integers(0, len(ADVENTURER_FIRST_NAMES)))]
        title = ADVENTURER_TITLES[int(rng.integers(0, len(ADVENTURER_TITLES)))]
        level = int(np.clip(rng.normal(7.0 + 3.0 * (cal.season - 1) * 0.2, 3.8), 1, 20))
        dog_draw = float(rng.random())
        if dog_draw < 0.14:
            has_dog = True
            dog_size: CompanionDogSize = "small" if float(rng.random()) < 0.65 else "large"
        else:
            has_dog = False
            dog_size = "none"
        visitors.append(
            AdventurerVisitor(
                name=f"{first} {title}",
                character_class=cls,
                level=level,
                has_companion_dog=has_dog,
                companion_dog_size=dog_size,
            )
        )
    return visitors


def l1_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True))


def seasonal_preference(character_class: AdventurerClass, season: int) -> tuple[int, int, int, int]:
    cycle_season = ((max(1, season) - 1) % 4) + 1
    return SEASONAL_CLASS_PREFERENCES[cycle_season][character_class]


def evaluate_offer(
    visitor: AdventurerVisitor,
    recipe: PotionRecipe,
    *,
    event: WorldEvent,
    class_reputation: float,
) -> OfferEvaluation:
    pref = CLASS_PREFERENCES[visitor.character_class]
    mix = recipe.mix.as_tuple()
    dist = l1_distance(pref, mix)
    utility_match = max(0.0, 1.0 - dist / 200.0)

    event_mult = 1.0 + 0.30 * (EVENT_CLASS_BOOST[event].get(visitor.character_class, 1.0) - 1.0)
    level_bonus = 2.6 * (visitor.level - 1)
    rep_mult = 0.88 + 0.24 * float(np.clip(class_reputation, 0.0, 1.0))

    raw_wtp = (CLASS_BASE_WTP[visitor.character_class] + level_bonus) * event_mult * rep_mult
    # Non-linear match curve penalizes mismatched brews while rewarding tight class matches.
    reservation_price = raw_wtp * (0.28 + 1.02 * (utility_match**1.45))

    logit = (reservation_price - float(recipe.price_gold)) / PRICE_TEMPERATURE_GOLD
    logit_clamped = max(-30.0, min(30.0, logit))
    buy_prob = 1.0 / (1.0 + math.exp(-logit_clamped))
    return OfferEvaluation(
        utility_match=utility_match,
        reservation_price=reservation_price,
        buy_probability=buy_prob,
    )


def evaluate_offer_seasonal(
    visitor: AdventurerVisitor,
    recipe: PotionRecipe,
    *,
    season: int,
    event: WorldEvent,
    class_reputation: float,
) -> OfferEvaluation:
    """Evaluate visitor purchase probability under seasonal drift and Purist vs. Flexible curves."""
    pref = seasonal_preference(visitor.character_class, season)
    mix = recipe.mix.as_tuple()
    dist = l1_distance(pref, mix)

    event_mult = 1.0 + 0.30 * (EVENT_CLASS_BOOST[event].get(visitor.character_class, 1.0) - 1.0)
    level_bonus = 2.4 * (visitor.level - 1)
    rep_mult = 0.88 + 0.24 * float(np.clip(class_reputation, 0.0, 1.0))
    raw_wtp = (CLASS_BASE_WTP[visitor.character_class] + level_bonus) * event_mult * rep_mult

    archetype = CLASS_ARCHETYPE[visitor.character_class]
    if archetype == "purist":
        if dist > PURIST_L1_CUTOFF:
            return OfferEvaluation(utility_match=0.0, reservation_price=0.0, buy_probability=0.0)
        utility_match = (1.0 - dist / float(PURIST_L1_CUTOFF)) ** 1.25
        # Purists pay a precision premium when the recipe sits inside their tolerance band.
        reservation_price = raw_wtp * (0.45 + 0.88 * utility_match)
        temp = PRICE_TEMPERATURE_GOLD * 0.85
    else:
        utility_match = max(0.0, 1.0 - dist / 200.0)
        # Flexibles substitute off-target blends when discounted below their distance-adjusted reservation.
        reservation_price = raw_wtp * (0.32 + 0.96 * (utility_match**1.35))
        temp = PRICE_TEMPERATURE_GOLD * 1.05

    logit = (reservation_price - float(recipe.price_gold)) / temp
    logit_clamped = max(-30.0, min(30.0, logit))
    buy_prob = 1.0 / (1.0 + math.exp(-logit_clamped))
    return OfferEvaluation(
        utility_match=utility_match,
        reservation_price=reservation_price,
        buy_probability=buy_prob,
    )


def choose_sku_mnl(
    visitor: AdventurerVisitor,
    active_recipes: list[PotionRecipe],
    *,
    season: int,
    event: WorldEvent,
    class_reputation: float,
    rng: np.random.Generator,
) -> tuple[PotionRecipe, OfferEvaluation, bool]:
    """Compute Multinomial Logit choice probabilities over active SKUs and an outside option to walk away."""
    evals = [
        evaluate_offer_seasonal(
            visitor,
            recipe,
            season=season,
            event=event,
            class_reputation=class_reputation,
        )
        for recipe in active_recipes
    ]

    # Pick the visitor's most attractive inspected SKU for telemetry even if they walk away.
    best_idx = max(range(len(active_recipes)), key=lambda i: (evals[i].buy_probability, evals[i].utility_match))

    eligible_indices = [i for i, ev in enumerate(evals) if ev.buy_probability > 0.0]
    if not eligible_indices:
        return active_recipes[best_idx], evals[best_idx], False

    temp = (
        PRICE_TEMPERATURE_GOLD * 0.85
        if CLASS_ARCHETYPE[visitor.character_class] == "purist"
        else PRICE_TEMPERATURE_GOLD * 1.05
    )
    # Log-sum-exp stabilized Multinomial Logit with outside option utility = 0.0.
    utilities = [
        max(-30.0, min(30.0, (evals[i].reservation_price - float(active_recipes[i].price_gold)) / temp))
        for i in eligible_indices
    ]
    max_u = max(0.0, max(utilities))
    exp_items = [math.exp(u - max_u) for u in utilities]
    exp_outside = math.exp(0.0 - max_u)
    denom = exp_outside + sum(exp_items)
    probs = [e / denom for e in exp_items]
    outside_prob = exp_outside / denom

    draw = float(rng.random())
    if draw < outside_prob:
        return active_recipes[best_idx], evals[best_idx], False

    acc = outside_prob
    for idx, prob in zip(eligible_indices, probs, strict=True):
        acc += prob
        if draw <= acc:
            return active_recipes[idx], evals[idx], True

    last_idx = eligible_indices[-1]
    return active_recipes[last_idx], evals[last_idx], True


def generate_barrel_offers(*, tick: int, rng: np.random.Generator) -> list[BarrelOffer]:
    offers: list[BarrelOffer] = []
    channels: tuple[Channel, ...] = ("red", "green", "blue", "dark")
    for ch in channels:
        for tier_name, ml_per_barrel, base_price in BARREL_TIERS:
            jitter = float(rng.uniform(0.92, 1.08))
            price = max(50, round(base_price * CHANNEL_PRICE_MULT[ch] * jitter))
            qty_avail = 4 if tier_name == "SMALL" else (3 if tier_name == "MEDIUM" else 2)
            offers.append(
                BarrelOffer(
                    sku=f"{tier_name}_{ch.upper()}_BARREL",
                    channel=ch,
                    ml_per_barrel=ml_per_barrel,
                    price_gold=price,
                    quantity_available=qty_avail,
                )
            )
    return offers
