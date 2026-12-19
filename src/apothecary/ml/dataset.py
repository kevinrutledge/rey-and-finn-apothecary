"""Feature extraction at decision time and temporal splits that hold out future seasons."""

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from apothecary.ledger import ApothecaryLedger
from apothecary.policies import HeuristicPolicy
from apothecary.simulator import ApothecarySimulator, VisitObservation
from apothecary.world import (
    ADVENTURER_CLASSES,
    TICKS_PER_SEASON,
    WEEKDAYS,
    WORLD_EVENTS,
)

__all__ = [
    "CAT_CARDINALITIES",
    "CONTINUOUS_FEATURE_NAMES",
    "EXPLORATION_PRICE_NOISE_GOLD",
    "TemporalSplit",
    "build_temporal_dataset",
    "extract_feature_arrays",
    "single_context_arrays",
]

# Randomized price exploration SD during logging so conversion models observe true price elasticity.
EXPLORATION_PRICE_NOISE_GOLD = 22.0

CLASS_TO_IDX: dict[str, int] = {cls: idx for idx, cls in enumerate(ADVENTURER_CLASSES)}
EVENT_TO_IDX: dict[str, int] = {ev: idx for idx, ev in enumerate(WORLD_EVENTS)}

# Cardinalities for the three categorical entity-embedding inputs: (class, event, weekday).
CAT_CARDINALITIES: tuple[int, int, int] = (
    len(ADVENTURER_CLASSES),
    len(WORLD_EVENTS),
    len(WEEKDAYS),
)

CONTINUOUS_FEATURE_NAMES: tuple[str, ...] = (
    "sin_hour",
    "cos_hour",
    "sin_day",
    "cos_day",
    "level_norm",
    "red_frac",
    "green_frac",
    "blue_frac",
    "dark_frac",
    "price_norm",
    "class_reputation",
    "trailing_visits_norm",
)


@dataclass(frozen=True)
class TemporalSplit:
    train: list[VisitObservation]
    val: list[VisitObservation]
    test: list[VisitObservation]


def build_temporal_dataset(
    *,
    seed: int,
    demand_shock_season: int | None = None,
    ticks_per_season_override: int | None = None,
    work_dir: Path | None = None,
) -> TemporalSplit:
    season_len = ticks_per_season_override or TICKS_PER_SEASON
    total_ticks = season_len * 4

    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        ledger = ApothecaryLedger(
            Path(tmp) / f"dataset_{seed}.db",
            synchronous="NORMAL",
            reuse_connection=True,
        )
        try:
            sim = ApothecarySimulator(
                ledger=ledger,
                policy=HeuristicPolicy(),
                seed=seed,
                demand_shock_season=demand_shock_season,
                record_observations=True,
                explore_price_noise=EXPLORATION_PRICE_NOISE_GOLD,
            )
            sim.step_many(total_ticks)
            all_obs = [obs for obs in sim.visit_records if obs.in_stock == 1]
        finally:
            ledger.close()

    train_end = season_len * 2
    val_end = season_len * 3
    train = [obs for obs in all_obs if obs.tick < train_end]
    val = [obs for obs in all_obs if train_end <= obs.tick < val_end]
    test = [obs for obs in all_obs if obs.tick >= val_end]
    return TemporalSplit(train=train, val=val, test=test)


def single_context_arrays(
    *,
    character_class: str,
    event: str,
    day_index: int,
    hour: int,
    level: float,
    red: int,
    green: int,
    blue: int,
    dark: int,
    price_gold: int,
    class_reputation: float,
    trailing_class_visits: float,
) -> tuple[list[int], list[float]]:
    hour_angle = 2.0 * math.pi * hour / 24.0
    day_angle = 2.0 * math.pi * day_index / len(WEEKDAYS)
    cat = [
        CLASS_TO_IDX[character_class],
        EVENT_TO_IDX[event],
        day_index,
    ]
    cont = [
        math.sin(hour_angle),
        math.cos(hour_angle),
        math.sin(day_angle),
        math.cos(day_angle),
        level / 20.0,
        red / 100.0,
        green / 100.0,
        blue / 100.0,
        dark / 100.0,
        price_gold / 100.0,
        class_reputation,
        trailing_class_visits / 10.0,
    ]
    return (cat, cont)


def extract_feature_arrays(
    observations: Sequence[VisitObservation],
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.int64], NDArray[np.float32]]:
    cat_rows: list[list[int]] = []
    cont_rows: list[list[float]] = []
    y_buy: list[int] = []
    y_gold: list[float] = []

    for obs in observations:
        cat, cont = single_context_arrays(
            character_class=obs.character_class,
            event=obs.event,
            day_index=obs.day_index,
            hour=obs.hour,
            level=float(obs.level),
            red=obs.red,
            green=obs.green,
            blue=obs.blue,
            dark=obs.dark,
            price_gold=obs.price_gold,
            class_reputation=obs.class_reputation,
            trailing_class_visits=obs.trailing_class_visits,
        )
        cat_rows.append(cat)
        cont_rows.append(cont)
        y_buy.append(obs.purchased)
        y_gold.append(float(obs.gold_paid))

    return (
        np.asarray(cat_rows, dtype=np.int64),
        np.asarray(cont_rows, dtype=np.float32),
        np.asarray(y_buy, dtype=np.int64),
        np.asarray(y_gold, dtype=np.float32),
    )
