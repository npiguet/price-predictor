"""Section f: the play/draw split-half reliability and the play−draw
difference's correlates (R3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import probe_lib as pl
from _lib.stats import spearman_brown as sb
from _lib.stats import wcorr, wls

from l_analyze_parts.report import Corpus, K, Report

MIN_HALF_N = 25        # in-deck observations in each half, for the split-half frame
MIN_SIZE_CARDS = 30    # cards in a min-half-n bucket, for its row
MIN_DIFF_N = 200       # in-deck observations, for the play−draw correlates
MIN_RELIABILITY_N = 100  # observations per half, for the full-label reliability
HALF_PAIRS = [
    ("play_score", "h0_play_score", "h1_play_score"),
    ("draw_score", "h0_draw_score", "h1_draw_score"),
    ("score_overall", "h0_score", "h1_score"),
    ("played_rate", "h0_played_rate", "h1_played_rate"),
    ("play_score − draw_score", "dif0", "dif1"),
]
SIZE_BUCKETS = [(25, 100), (100, 250), (250, 500), (500, 1000), (1000, 3000), (3000, 10**9)]
CORRELATES = [("haste", "kw_haste"), ("sweeper", "ph_sweeper"),
              ("counterspell", "ph_counterspell"),
              ("flash", "kw_flash"), ("defender", "kw_defender"),
              ("card-draw spell", "draw_spell"),
              ("unconditional removal", "ph_uncond_removal"),
              ("mana rock", "mana_rock"), ("kicker", "ph_kicker"),
              ("fight", "ph_fight"), ("MV (per point)", "mv")]


@dataclass(frozen=True)
class PlayDrawNoise:
    """The cards the correlates are fitted on (``D``, with ``dif``), the
    observed SD of their play−draw difference and its full-label reliability."""

    D: pd.DataFrame
    obs_sd: float
    rel_full: float


def split_half_frame(df: pd.DataFrame) -> pd.DataFrame:
    H = df[(df.h0_n >= MIN_HALF_N) & (df.h1_n >= MIN_HALF_N)].copy()
    H["hw"] = np.minimum(H.h0_n, H.h1_n)
    return H


def half_table(rep: Report, H: pd.DataFrame) -> None:
    rows = []
    for lab, c0, c1 in HALF_PAIRS:
        r = wcorr(H[c0], H[c1], H.hw)
        ru = wcorr(H[c0], H[c1])
        rows.append([lab, len(H), f"{r:+.3f}", f"{sb(r):+.3f}", f"{ru:+.3f}",
                     f"{sb(ru):+.3f}"])
    rep.table(rows, ["quantity", "n cards", "r_half (n-weighted)",
                     "r_full (SB, weighted)", "r_half (unweighted)",
                     "r_full (SB, unweighted)"])


def size_table(rep: Report, H: pd.DataFrame) -> None:
    rows = []
    for lo, hi in SIZE_BUCKETS:
        g = H[(H.hw >= lo) & (H.hw < hi)]
        if len(g) < MIN_SIZE_CARDS:
            continue
        r_sp = wcorr(g.h0_play_score, g.h1_play_score)
        r_df = wcorr(g.dif0, g.dif1)
        rows.append([f"{lo}–{hi if hi < 10**8 else '∞'}", len(g),
                     f"{r_sp:+.3f}", f"{sb(r_sp):+.3f}",
                     f"{r_df:+.3f}", f"{sb(r_df):+.3f}"])
    rep.table(rows, ["min-half n bucket", "cards", "r_half play_score",
                     "r_full play_score", "r_half play−draw diff",
                     "r_full play−draw diff"])


def play_draw_noise(df: pd.DataFrame, H: pd.DataFrame) -> PlayDrawNoise:
    D = df[df.n_in_deck >= MIN_DIFF_N].copy()
    D["dif"] = D.play_score - D.draw_score
    D["wt"] = D.n_in_deck / (D.n_in_deck + K)
    Hd = H[(H.hw >= MIN_RELIABILITY_N)]
    return PlayDrawNoise(D, D.dif.std(), sb(wcorr(Hd.dif0, Hd.dif1)))


def say_noise(rep: Report, noise: PlayDrawNoise) -> None:
    obs_sd, rel_full = noise.obs_sd, noise.rel_full
    rep.say(f"Observed SD of the play−draw difference (cards with n ≥ {MIN_DIFF_N}): "
            f"**{obs_sd:.4f}**. With full-label reliability "
            f"**{rel_full:.3f}** (cards with ≥ {MIN_RELIABILITY_N} obs per half), "
            f"true signal SD = "
            f"{obs_sd * np.sqrt(max(rel_full, 0)):.4f} and noise SD = "
            f"{obs_sd * np.sqrt(max(1 - rel_full, 0)):.4f}.")
    rep.say()


def correlate_row(lab: str, col: str, noise: PlayDrawNoise) -> list:
    """One correlate's WLS coefficient on the play−draw difference."""
    D = noise.D
    x = D[col].astype(float).to_numpy()
    if col == "mv":
        X = np.column_stack([np.ones(len(D)), D.is_creature.fillna(0), x])
    else:
        X = np.column_stack([np.ones(len(D)), *pl.mv_controls(D, creature=True), x])
    fit = wls(X, D.dif, D.wt)
    b, se = fit.beta, fit.se
    noise_sd = noise.obs_sd * np.sqrt(max(1 - noise.rel_full, 1e-9))
    return [lab, int(np.nansum(x)) if col != "mv" else fit.n,
            f"{b[-1]:+.4f}", f"{se[-1]:.4f}",
            f"{b[-1] / se[-1]:+.1f}",
            f"{b[-1] / noise_sd:+.3f}"]


def noise_floor(rep: Report, corpus: Corpus) -> None:
    """(f) the play/draw split-half reliability and the difference's correlates."""
    rep.say("## f. Play/draw noise floor (R3)")
    rep.say()
    rep.say("Split halves assign each game alternately to half 0 / half 1 by that "
            "card's own in-deck appearance counter, so the two halves are matched in "
            f"n by construction. Correlations are on cards with ≥ {MIN_HALF_N} in-deck "
            "observations *in each half*; `r_half` is the raw split-half "
            "correlation and `r_full` its Spearman-Brown extrapolation to the "
            "full-corpus label.")
    rep.say()
    H = split_half_frame(corpus.df)
    half_table(rep, H)
    size_table(rep, H)
    noise = play_draw_noise(corpus.df, H)
    say_noise(rep, noise)
    rep.say("Correlates of the play−draw difference, WLS with MV/MV²/creature "
            f"controls (cards n ≥ {MIN_DIFF_N}):")
    rep.table([correlate_row(lab, col, noise) for lab, col in CORRELATES],
              ["correlate", "n", "Δ(play−draw)", "HC0 SE", "t", "in noise-SD units"])
