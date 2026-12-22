"""What a match leaves behind: who won, the outcome and its cards-played rows,
and the win rates of a scorer playtest.

Hides how a playtest's grid of outcomes adds up to per-pool and aggregate rates.
"""

from sealed.domain.match._outcome import CardsPlayedRow, MatchOutcome, Side, match_winner
from sealed.domain.match._playtest import PlaytestOutcome, PlaytestResults, aggregate_results

__all__ = [
    "CardsPlayedRow",
    "MatchOutcome",
    "PlaytestOutcome",
    "PlaytestResults",
    "Side",
    "aggregate_results",
    "match_winner",
]
