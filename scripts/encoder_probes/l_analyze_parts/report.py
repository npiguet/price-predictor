"""The Markdown report ``l_analyze`` writes, its number formats, and the
analysis frame every section reads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import probe_lib as pl
from _lib.markdown import md_table

SD_PLAY_SCORE = pl.SD["play_score"]
K = 20.0       # a card's weight is n_in_deck / (n_in_deck + K)
MIN_N = 50     # in-deck observations for a card to enter the analysis frame
CH = ["w", "m", "d", "score_overall", "play_score"]
# Below this, the identity's largest residual is rounding.
FLOAT_NOISE = 1e-9
MIN_MV_ROW = 20  # cards in a mana value's row of a by-MV table


class Report:
    """The Markdown report, echoed to the console as it is written."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, s: str = "") -> None:
        self.lines.append(s)
        print(s)

    def table(self, rows, header) -> None:
        self.say(md_table(header, rows))
        self.say()


def f3(x):
    return "—" if not np.isfinite(x) else f"{x:+.4f}"


def f3u(x):
    return "—" if not np.isfinite(x) else f"{x:.4f}"


def mv_rows(frame: pd.DataFrame):
    """``(label, cards)`` per mana value 0..7, then 8+, skipping thin rows."""
    for mv in range(0, 9):
        g = frame[frame.mv == mv] if mv < 8 else frame[frame.mv >= 8]
        if len(g) >= MIN_MV_ROW:
            yield (mv if mv < 8 else "8+"), g


@dataclass(frozen=True)
class Corpus:
    """What the sections read: every card joined (``df``), the analysis frame
    of cards with ``MIN_N`` in-deck observations (``C``), the mediation table
    as written (``med``) with its ``meta``, and C's weighted mean m and w."""

    df: pd.DataFrame
    C: pd.DataFrame
    med: pd.DataFrame
    meta: dict
    mbar: float
    wbar: float
