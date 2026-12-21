"""Sealed's line-oriented corpus files: pools, generated decks, match outcomes
and cards played.

Hides their line grammar (``;``-separated records, ``|``-separated card lists,
the field counts and order), the label a generated-decks line can hold, gzip,
what a malformed or trailing partial line does, and how a generated-decks file
is written: its line terminator, flushing, and what resuming one keeps. Callers get the domain
records (``SealedPool``, ``GeneratedDeck``, ``MatchOutcome``, ``CardsPlayedRow``
in ``sealed.domain``).
"""

from sealed.infrastructure.corpus_files._cards_played import iter_cards_played
from sealed.infrastructure.corpus_files._decks import (
    GeneratedDecksWriter,
    deck_label,
    read_generated_decks,
    read_pools,
)
from sealed.infrastructure.corpus_files._match_outcomes import iter_match_outcomes

__all__ = [
    "GeneratedDecksWriter",
    "deck_label",
    "iter_cards_played",
    "iter_match_outcomes",
    "read_generated_decks",
    "read_pools",
]
