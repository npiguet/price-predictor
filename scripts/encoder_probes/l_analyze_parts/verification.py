"""Section 0: the recomputed counters against the label snapshot, and the
mediation identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from l_analyze_parts.report import FLOAT_NOISE, Corpus, Report
from price_predictor.application.winnability_label_file import require_label_columns

COUNTERS = ["wins_when_played", "wins_when_in_deck", "losses_when_played",
            "losses_when_in_deck"]
RATES = [("play_score", "raw_play_score"), ("draw_score", "raw_draw_score"),
         ("played_rate", "raw_played_rate"), ("cast_lift", "raw_cast_lift")]
RATE_ATOL = 6e-6


def snapshot_rows(mm: pd.DataFrame) -> tuple[list, np.ndarray]:
    """The table's rows (match fraction per quantity) and, per card, whether
    every quantity matches."""
    rows = []
    every = np.ones(len(mm), dtype=bool)
    for c in COUNTERS:
        same = mm[c] == mm[c + "_s"]
        every &= same.to_numpy()
        rows.append([c, f"{same.mean():.6f}", int((mm[c] - mm[c + "_s"]).abs().max())])
    for c, s in RATES:
        ok = np.isclose(mm[c], mm[s], atol=RATE_ATOL, equal_nan=True)
        every &= np.asarray(ok)
        rows.append([f"{c} vs {s}", f"{ok.mean():.6f}", "—"])
    return rows, every


def omitted_sentence(med: pd.DataFrame, snap: pd.DataFrame) -> str:
    """The recomputed corpus's cards the snapshot lacks, each with its n_in_deck."""
    omitted = med[~med.card_name.isin(set(snap.card_name))].sort_values("card_name")
    if not len(omitted):
        return "the snapshot holds every card of the recomputed corpus."
    return (f"the recomputed corpus additionally contains {len(omitted)} card(s) the "
            "snapshot omits: " + ", ".join(f"{r.card_name} (n_in_deck = {r.n_in_deck})"
                                            for r in omitted.itertuples()) + ".")


def identity(rep: Report, df: pd.DataFrame) -> None:
    ident = df.m * (2 * df.w - 1) + df.d / 2
    res = (ident - df.score_overall).abs()
    rep.say(f"Identity `score = m·(2w−1) + d/2`: max |residual| over all "
            f"{res.notna().sum():,} cards with both counters = "
            f"**{np.nanmax(res):.3e}** "
            f"({'' if np.nanmax(res) < FLOAT_NOISE else '**above** '}floating-point noise).")
    rep.say()


def verification(rep: Report, corpus: Corpus, winnability_labels: Path) -> None:
    rep.say("## 0. Verification")
    rep.say()
    snap = pd.read_csv(winnability_labels, sep=";", dtype={"card_name": str})
    require_label_columns(list(snap.columns), winnability_labels)
    mm = corpus.med.merge(snap, on="card_name", suffixes=("", "_s"))
    rows, every = snapshot_rows(mm)
    rep.table(rows, ["quantity", "exact-match fraction vs snapshot", "max abs diff"])
    rep.say(f"{int(every.sum()):,} of the {len(snap):,} snapshot cards reproduce every "
            f"quantity above (counters equal, rates within 6e-6); "
            f"{omitted_sentence(corpus.med, snap)}")
    rep.say()
    identity(rep, corpus.df)
