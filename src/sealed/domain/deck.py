"""Deck: the cards, copies counted, built from a sealed pool."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

# Basic land identity is domain knowledge (not a file-lookup detail), so it
# lives here.
# Every card with the Basic supertype, the rule the connector's ``BasicLands``
# takes from Forge, so the pools and cards-played rows it writes and the decks
# read here agree: Wastes and the snow-covered basics count too.
BASIC_LAND_NAMES: frozenset[str] = frozenset(
    {
        "plains", "island", "swamp", "mountain", "forest", "wastes",
        "snow-covered plains", "snow-covered island", "snow-covered swamp",
        "snow-covered mountain", "snow-covered forest", "snow-covered wastes",
    }
)


@dataclass(frozen=True, eq=False)
class Deck:
    """A built deck: card names in build order, duplicate copies repeated.

    A deck is identified by its cards and their copy counts, not by their
    order: two decks holding the same cards compare and hash equal.

    The set the deck was drawn from is context owned by the deck's container (a
    ``SealedPool``, a ``GeneratedDeck`` line, or a match), so it is not stored
    on the deck itself.
    """

    cards: tuple[str, ...]

    @classmethod
    def of(cls, names: Iterable[str]) -> "Deck":
        """Build a ``Deck`` from any sequence of card names."""
        return cls(tuple(names))

    def __len__(self) -> int:
        return len(self.cards)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Deck):
            return NotImplemented
        return self._sorted_cards() == other._sorted_cards()

    def __hash__(self) -> int:
        return hash(self._sorted_cards())

    def _sorted_cards(self) -> tuple[str, ...]:
        return tuple(sorted(self.cards))

    def card_multiset(self) -> Counter[str]:
        """Card name → copy count: what identifies the deck."""
        return Counter(self.cards)

    def nonbasic_cards(self) -> list[str]:
        """Cards excluding basic lands, order preserved, duplicates repeated."""
        return [c for c in self.cards if c.lower() not in BASIC_LAND_NAMES]


@dataclass(frozen=True, slots=True)
class SealedPool:
    """One sealed pool: a set code and the pool's card names (a pools-file line)."""

    set_code: str
    cards: list[str]


@dataclass(frozen=True, slots=True)
class GeneratedDeck:
    """A labelled, set-stamped ``Deck`` (a generated-decks file line).

    ``label`` is the deck label (e.g. ``"gen-2"``,
    ``"gen-3-experimental"``) recorded by ``build-decks --label`` and used
    by ``match-outcomes`` as the ``method_A`` / ``method_B`` value when this
    deck is sampled into a self-play match. ``rule`` is the rule a steered
    altered-card round's deck is aimed at (the line's fourth column); None for
    every other deck.
    """

    label: str
    set_code: str
    deck: Deck
    rule: str | None = None

    @property
    def cards(self) -> tuple[str, ...]:
        return self.deck.cards
