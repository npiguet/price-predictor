"""Building decks from sealed pools with a trained model: a builder picks 23 nonland
cards by deck search or by a deck picker's pick walk and adds the basic lands.

Hides which cards of a pool are embeddable and how many it takes, the picker's
tensors and its width check, the completion with basic lands, the one deck per
pool of a run and its resume, how a deck's cards are batched for the scorer, and
how a deck is laid out for reading.
"""

from sealed.application.deck_building._builder import Builder
from sealed.application.deck_building._listing import format_decks_for_display
from sealed.application.deck_building._run import generate_decks
from sealed.application.deck_building._scoring import score_decks

__all__ = ["Builder", "format_decks_for_display", "generate_decks", "score_decks"]
