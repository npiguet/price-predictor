"""A sealed pool, a deck built from it, and the basic lands that complete it.

Hides how two decks of the same cards compare equal and the manabase heuristic
that shares the basic lands out between the colours.
"""

from sealed.domain.deck._deck import BASIC_LAND_NAMES, Deck, GeneratedDeck, SealedPool
from sealed.domain.deck._manabase import compute_basic_lands

__all__ = ["BASIC_LAND_NAMES", "Deck", "GeneratedDeck", "SealedPool", "compute_basic_lands"]
