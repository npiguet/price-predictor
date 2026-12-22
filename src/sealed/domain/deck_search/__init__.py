"""Building a deck from a sealed pool by search with the deck scorer.

Hides the working deck and its single-card moves, the restarts and the
colour-pair starts, and the annealing schedule.
"""

from sealed.domain.deck_search._moves import NONLAND_DECK_SIZE
from sealed.domain.deck_search._search import (
    COLOR_PAIRS_STRATEGY,
    DeckSearch,
    DeckSearchSettings,
)

__all__ = ["COLOR_PAIRS_STRATEGY", "NONLAND_DECK_SIZE", "DeckSearch", "DeckSearchSettings"]
