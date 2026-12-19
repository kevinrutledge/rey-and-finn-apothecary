"""Personality state machine for Rey and Finn, the shop's two miniature dachshunds."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "DogAction",
    "DogInteractionResult",
    "DogMood",
    "DogStatus",
    "ShopDogsState",
]

DogName = Literal["rey", "finn"]
DogAction = Literal["pet", "give_treat", "command_stay", "check_crates"]
DogMood = Literal[
    "cozy_on_bed",
    "greeting_door",
    "scrounging_crates",
    "obedient_sit",
    "happy_wags",
    "watchful_space",
]

# Classic dachshund obedience probabilities: Finn listens more reliably, mischievous Rey is more stubborn.
FINN_STAY_PROBABILITY = 0.86
REY_STAY_PROBABILITY = 0.52


@dataclass
class DogStatus:
    name: DogName
    display_name: str
    coat: str
    build: str
    mood: DogMood
    status_line: str
    pets_received: int = 0
    treats_received: int = 0
    mischief_count: int = 0


@dataclass(frozen=True)
class DogInteractionResult:
    dog: DogName
    action: str
    mood: DogMood
    message: str
    obeyed: bool | None = None


class ShopDogsState:
    """Deterministic shop-floor behavior for Rey and Finn (never alters accounting ledgers)."""

    def __init__(self) -> None:
        self.rey = DogStatus(
            name="rey",
            display_name="Rey",
            coat="Smooth-haired black-and-tan dapple with dark face, subtle gray toward belly, and brown paws",
            build="Very short compact female mini dachshund with small ears, a small snout, and a naturally round belly",
            mood="cozy_on_bed",
            status_line="Curled on her doorway bed, nose twitching toward the herb crates.",
        )
        self.finn = DogStatus(
            name="finn",
            display_name="Finn",
            coat="Classic smooth-haired red",
            build="Longer-bodied elder mini dachshund with a slightly deer-like snout",
            mood="cozy_on_bed",
            status_line="Resting loyally on his hearthside bed by the counter, keeping watch.",
        )
        self.recent_events: list[str] = [
            "Rey and Finn settled onto their doggy beds as the shop lantern flickered on."
        ]

    def log_event(self, text: str) -> None:
        self.recent_events.insert(0, text)
        if len(self.recent_events) > 20:
            del self.recent_events[20:]

    def interact(
        self,
        dog: DogName,
        action: DogAction,
        *,
        owner_provided_treat: bool = True,
        seed: int = 0,
    ) -> DogInteractionResult:
        rng = np.random.default_rng(seed * 997 + len(self.recent_events) * 31 + (1 if dog == "rey" else 2))

        if dog == "rey":
            if action == "pet":
                self.rey.pets_received += 1
                self.rey.mood = "happy_wags"
                msg = "Rey rolled onto her dapple belly for rubs, short ears perked and tail thumping her bed."
                self.rey.status_line = msg
                self.log_event(msg)
                return DogInteractionResult(dog="rey", action=action, mood=self.rey.mood, message=msg)

            if action == "give_treat":
                self.rey.treats_received += 1
                self.rey.mood = "happy_wags"
                msg = "Rey snapped up the biscuit eagerly and immediately sniffed for crumbs."
                self.rey.status_line = msg
                self.log_event(msg)
                return DogInteractionResult(dog="rey", action=action, mood=self.rey.mood, message=msg)

            if action == "command_stay":
                obeyed = bool(float(rng.random()) < REY_STAY_PROBABILITY)
                if obeyed:
                    self.rey.mood = "obedient_sit"
                    msg = "Rey gave a stubborn huff, then sat neatly on her doorway bed."
                else:
                    self.rey.mood = "scrounging_crates"
                    self.rey.mischief_count += 1
                    msg = "Rey pretended not to hear 'stay' and darted off to explore the spice crates."
                self.rey.status_line = msg
                self.log_event(msg)
                return DogInteractionResult(
                    dog="rey", action=action, mood=self.rey.mood, message=msg, obeyed=obeyed
                )

            # check_crates
            self.rey.mood = "cozy_on_bed"
            msg = "You guided Rey away from the unsupervised herb sacks back to her doggy bed for a cuddle."
            self.rey.status_line = msg
            self.log_event(msg)
            return DogInteractionResult(dog="rey", action=action, mood=self.rey.mood, message=msg)

        # Finn's loyal, dignified elder dachshund behaviors.
        if action == "pet":
            self.finn.pets_received += 1
            self.finn.mood = "happy_wags"
            msg = "Finn leaned warmly against your leg from his red bed, long tail wagging steadily."
            self.finn.status_line = msg
            self.log_event(msg)
            return DogInteractionResult(dog="finn", action=action, mood=self.finn.mood, message=msg)

        if action == "give_treat":
            if owner_provided_treat:
                self.finn.treats_received += 1
                self.finn.mood = "obedient_sit"
                msg = "Because you handed the treat over yourself, Finn sat politely and accepted it gently."
                self.finn.status_line = msg
                self.log_event(msg)
                return DogInteractionResult(dog="finn", action=action, mood=self.finn.mood, message=msg)

            self.finn.mood = "watchful_space"
            msg = "Finn glanced back at you first, preferring treats handed out by his owner."
            self.finn.status_line = msg
            self.log_event(msg)
            return DogInteractionResult(dog="finn", action=action, mood=self.finn.mood, message=msg)

        if action == "command_stay":
            obeyed = bool(float(rng.random()) < FINN_STAY_PROBABILITY)
            if obeyed:
                self.finn.mood = "obedient_sit"
                msg = "Finn paused a beat in classic dachshund fashion, then held a loyal stay beside the counter."
            else:
                self.finn.mood = "cozy_on_bed"
                msg = "Finn stayed close to you instead, stubbornly refusing to leave his favorite rug corner."
            self.finn.status_line = msg
            self.log_event(msg)
            return DogInteractionResult(
                dog="finn", action=action, mood=self.finn.mood, message=msg, obeyed=obeyed
            )

        self.finn.mood = "cozy_on_bed"
        msg = "Finn never touched the unsupervised crates and stayed faithfully on his hearthside bed."
        self.finn.status_line = msg
        self.log_event(msg)
        return DogInteractionResult(dog="finn", action=action, mood=self.finn.mood, message=msg)

    def greet_visitor(
        self,
        *,
        visitor_name: str,
        character_class: str,
        has_companion_dog: bool,
        companion_dog_size: str,
        tick: int,
    ) -> DogInteractionResult:
        if has_companion_dog and companion_dog_size == "small":
            self.rey.mood = "greeting_door"
            self.finn.mood = "obedient_sit"
            msg = (
                f"{visitor_name} ({character_class}) walked in with a small pup, so Rey trotted off her bed "
                "to say hello first while Finn relaxed once Rey broke the ice."
            )
            self.rey.status_line = "Happily greeting a small companion pup by the doorway."
            self.finn.status_line = "Watching politely after Rey initiated the greeting."
            self.log_event(msg)
            return DogInteractionResult(dog="rey", action="greet", mood=self.rey.mood, message=msg)

        if has_companion_dog and companion_dog_size == "large":
            self.finn.mood = "watchful_space"
            self.rey.mood = "cozy_on_bed"
            msg = (
                f"{visitor_name}'s big hound stepped too close, prompting elder Finn to give a clear personal-space "
                "warning from his bed while keeping calm beside the counter."
            )
            self.finn.status_line = "Asking an unfamiliar large dog for respectful personal space."
            self.rey.status_line = "Watching curiously from her dapple cushion."
            self.log_event(msg)
            return DogInteractionResult(dog="finn", action="greet", mood=self.finn.mood, message=msg)

        if tick % 5 == 0:
            self.rey.mood = "scrounging_crates"
            self.rey.mischief_count += 1
            self.finn.mood = "cozy_on_bed"
            msg = (
                f"While {visitor_name} browsed the shelves, Rey snooped behind a cinnamon crate "
                "as loyal Finn stayed put on his bed."
            )
            self.rey.status_line = "Caught exploring near the herb crates."
            self.finn.status_line = "Keeping serious watch beside the counter."
            self.log_event(msg)
            return DogInteractionResult(dog="rey", action="mischief", mood=self.rey.mood, message=msg)

        self.rey.mood = "greeting_door"
        self.finn.mood = "happy_wags"
        msg = (
            f"{visitor_name} ({character_class}) stopped to greet Rey and Finn on their doggy beds "
            "before browsing the glowing vials."
        )
        self.rey.status_line = f"Wagging for {visitor_name} at the entrance."
        self.finn.status_line = f"Watching {visitor_name} calmly from his hearthside bed."
        self.log_event(msg)
        return DogInteractionResult(dog="finn", action="greet", mood=self.finn.mood, message=msg)
