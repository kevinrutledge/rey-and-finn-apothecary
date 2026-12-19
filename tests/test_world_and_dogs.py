"""Tests for the deterministic D&D fantasy economy and Rey & Finn dog state machine."""

import numpy as np

from apothecary.dogs import ShopDogsState
from apothecary.ledger import PotionMix, PotionRecipe
from apothecary.world import (
    ADVENTURER_CLASSES,
    TICKS_PER_SEASON,
    WEEKDAYS,
    calendar_for_tick,
    evaluate_offer,
    generate_barrel_offers,
    generate_tick_visitors,
    world_event_for_tick,
)


def test_calendar_and_events_are_deterministic() -> None:
    first = calendar_for_tick(0)
    assert first.season == 1
    assert first.week == 1
    assert first.weekday == WEEKDAYS[0]
    assert first.hour == 0

    next_season = calendar_for_tick(TICKS_PER_SEASON)
    assert next_season.season == 2
    assert next_season.week == 1

    e1 = world_event_for_tick(42, seed=7)
    e2 = world_event_for_tick(42, seed=7)
    assert e1 == e2

    shock = world_event_for_tick(TICKS_PER_SEASON * 3 + 5, seed=7, demand_shock_season=4)
    assert shock == "dragon_siege"


def test_offer_utility_prefers_class_matched_potions_and_lower_prices() -> None:
    rng = np.random.default_rng(123)
    visitors = generate_tick_visitors(tick=10, seed=123, reputation=dict.fromkeys(ADVENTURER_CLASSES, 0.5))
    assert len(visitors) >= 1
    fighter_like = visitors[0]
    fighter_like = fighter_like.__class__(
        name="Alden",
        character_class="Fighter",
        level=8,
        has_companion_dog=False,
        companion_dog_size="none",
    )

    matched = PotionRecipe("RED_HEAL", "Crimson Draught", PotionMix(100, 0, 0, 0), price_gold=55, active=True)
    mismatched = PotionRecipe("ARCANE", "Arcane Tonic", PotionMix(0, 0, 100, 0), price_gold=55, active=True)
    overpriced = PotionRecipe("RED_EXP", "Crimson Gold", PotionMix(100, 0, 0, 0), price_gold=220, active=True)

    p_match = evaluate_offer(fighter_like, matched, event="calm", class_reputation=0.5).buy_probability
    p_mismatch = evaluate_offer(fighter_like, mismatched, event="calm", class_reputation=0.5).buy_probability
    p_overpriced = evaluate_offer(fighter_like, overpriced, event="calm", class_reputation=0.5).buy_probability

    assert p_match > p_mismatch
    assert p_match > p_overpriced
    assert len(generate_barrel_offers(tick=1, rng=rng)) >= 4


def test_rey_and_finn_personality_state_machine() -> None:
    dogs = ShopDogsState()

    # Finn requires owner-provided treats from strangers; accepts when owner hands it over.
    stranger_refusal = dogs.interact("finn", "give_treat", owner_provided_treat=False, seed=1)
    assert "owner" in stranger_refusal.message.lower() or "you" in stranger_refusal.message.lower()
    assert dogs.finn.treats_received == 0

    owner_treat = dogs.interact("finn", "give_treat", owner_provided_treat=True, seed=1)
    assert dogs.finn.treats_received == 1
    assert "finn" in owner_treat.message.lower()

    # Finn obeys 'stay' more reliably than mischievous Rey across deterministic seeds.
    finn_obeys = sum(
        1 for s in range(40) if dogs.interact("finn", "command_stay", seed=s).obeyed is True
    )
    rey_obeys = sum(
        1 for s in range(40) if dogs.interact("rey", "command_stay", seed=s).obeyed is True
    )
    assert finn_obeys > rey_obeys

    # Unfamiliar large dog approaching without Rey initiating triggers Finn's personal-space cue.
    large_dog_event = dogs.greet_visitor(
        visitor_name="Garrick",
        character_class="Fighter",
        has_companion_dog=True,
        companion_dog_size="large",
        tick=5,
    )
    assert "space" in large_dog_event.message.lower() or "finn" in large_dog_event.message.lower()
    assert dogs.finn.mood == "watchful_space"

    # Small dog lets Rey initiate friendly greetings.
    small_dog_event = dogs.greet_visitor(
        visitor_name="Pip",
        character_class="Warlock",
        has_companion_dog=True,
        companion_dog_size="small",
        tick=6,
    )
    assert "rey" in small_dog_event.message.lower()
    assert dogs.rey.mood == "greeting_door"
