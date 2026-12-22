"""A Magic card described by its game attributes."""

from __future__ import annotations

from dataclasses import dataclass, field

from cards.domain.card_taxonomy import VALID_LAYOUTS
from cards.domain.converted_card._power_toughness import validate_pt_chars
from cards.domain.mana_cost import ManaCost
from cards.domain.printing_data import PrintingData


@dataclass(frozen=True)
class Card:
    """A Magic: The Gathering card described by its game attributes."""

    name: str
    types: list[str]
    supertypes: list[str] = field(default_factory=list)
    subtypes: list[str] = field(default_factory=list)
    mana_cost: ManaCost | None = None
    converted_ability_text: str | None = None
    keywords: list[str] = field(default_factory=list)
    power: str | None = None
    toughness: str | None = None
    loyalty: str | None = None
    layout: str = "normal"
    ability_count: int = 0
    printing_data: PrintingData | None = None
    #: The WUBRG letters of the colors the converted card's ``colors:`` header
    #: line states (empty for a stated colorless card), or None when it has
    #: no such line and its colors are its mana cost's.
    stated_colors: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Card name must not be empty")
        if not self.types:
            raise ValueError("Card must have at least one type")
        validate_pt_chars(self.power, "power")
        validate_pt_chars(self.toughness, "toughness")
        if self.layout not in VALID_LAYOUTS:
            raise ValueError(
                f"layout must be one of {sorted(VALID_LAYOUTS)}, got '{self.layout}'"
            )

    def is_land(self) -> bool:
        return any(t.lower() == "land" for t in self.types)

    def is_creature(self) -> bool:
        return any(t.lower() == "creature" for t in self.types)

    def has_devoid(self) -> bool:
        return "devoid" in (self.converted_ability_text or "").lower()

    def colors(self) -> frozenset[str]:
        """The card's colors as WUBRG letters: the stated colors when the
        converted card has a ``colors:`` line, else none for a devoid card or
        one with no mana cost, else the mana cost's."""
        if self.stated_colors is not None:
            return self.stated_colors
        if self.has_devoid() or self.mana_cost is None:
            return frozenset()
        return self.mana_cost.colours

    def is_colorless(self) -> bool:
        return not self.colors()
