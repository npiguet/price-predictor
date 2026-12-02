"""The column layout of ``l_mediation_table.pkl`` and the scores read from it.

``l_mediation.py`` writes four counter columns per stratum (wins and losses,
each when the card was played and when it was in the deck); ``l_analyze.py``
and ``l_mediation.py`` itself turn a stratum's four into its score, its
played rate and its observation count. A :class:`Stratum` names the four.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# The game-length buckets: one side's distinct cards played, and both sides'.
LEN_BUCKET_LABELS = ["0-4", "5-6", "7-8", "9-11", "12+"]
TOT_BUCKET_LABELS = ["0-10", "11-13", "14-16", "17-20", "21+"]


@dataclass(frozen=True)
class Stratum:
    """The name parts of one stratum's counter columns:
    ``{prefix}{outcome}_{when}{kind}{suffix}``, outcome ``wins``/``losses``
    and kind ``played``/``in_deck``."""

    prefix: str = ""
    suffix: str = ""
    when: str = ""

    def column(self, outcome: str, kind: str) -> str:
        return f"{self.prefix}{outcome}_{self.when}{kind}{self.suffix}"

    @property
    def on_the_play(self) -> Stratum:
        """The games of this stratum the side started (its ``_play`` columns)."""
        return Stratum(self.prefix, "_play")


# Every game, and the games the side started, as the top-level columns name them.
ALL_GAMES = Stratum(when="when_")
PLAY_GAMES = Stratum(suffix="_play")


def stratum_scores(df: pd.DataFrame, stratum: Stratum = Stratum()):
    """``(n_in_deck, score, played_rate)`` of one stratum's four counters, where
    score = (played and won − played and lost) / in-deck observations."""
    def col(outcome: str, kind: str) -> pd.Series:
        return df[stratum.column(outcome, kind)]

    n = col("wins", "in_deck") + col("losses", "in_deck")
    return (n, (col("wins", "played") - col("losses", "played")) / n,
            (col("wins", "played") + col("losses", "played")) / n)


def draw_score(df: pd.DataFrame, stratum: Stratum = Stratum()) -> pd.Series:
    """The score in games the side did not start: a stratum's all-games
    counters minus its on-the-play ones."""
    play = stratum.on_the_play

    def drawn(outcome: str, kind: str) -> pd.Series:
        return df[stratum.column(outcome, kind)] - df[play.column(outcome, kind)]

    return ((drawn("wins", "played") - drawn("losses", "played"))
            / (drawn("wins", "in_deck") + drawn("losses", "in_deck")))
