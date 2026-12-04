"""Section g: what cast_lift tracks, by MV and by class, and whether it is a
re-encoding of play_score, MV and played_rate (R4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from _lib.stats import wcorr, wls
from _lib.stats import weighted_mean as wmean

from l_analyze_parts.report import Report, f3, f3u, mv_rows

MIN_PLAYED = 20      # played and not-played observations a card needs
MIN_CLASS_CARDS = 5  # cards in a class, for its row
MIN_PLAYED_RATE = .02  # floor of played_rate in 1/played_rate
CORRELATES = (("MV", "mv"), ("played_rate", "played_rate"), ("play_score", "play_score"),
              ("score_overall", "score_overall"),
              ("d = P(played|win) − P(played|loss)", "d"),
              ("w = P(win | in deck)", "w"), ("total pips", "pips_total"))
CLASS_FLAGS = [
    ("fog / damage prevention", "ph_fog"),
    ("sweeper", "ph_sweeper"),
    ("mana rock", "mana_rock"),
    ("land", "is_land"),
    ("counterspell", "ph_counterspell"),
    ("morph", "ph_morph"),
    ("combat trick", "combat_trick"),
    ("card-draw spell", "draw_spell"),
    ("unconditional removal", "ph_uncond_removal"),
    ("creature", "is_creature"),
]
NESTED = [
    ("play_score", ["play_score"]),
    ("+ MV, MV²", ["play_score", "mv", "mv2"]),
    ("+ played_rate", ["play_score", "mv", "mv2", "played_rate"]),
    ("+ 1/played_rate", ["play_score", "mv", "mv2", "played_rate", "inv_pr"]),
    ("+ d", ["play_score", "mv", "mv2", "played_rate", "inv_pr", "d"]),
    ("score_overall + played_rate + 1/played_rate (algebraic)",
     ["score_overall", "played_rate", "inv_pr"]),
]


def by_mv(rep: Report, G: pd.DataFrame) -> None:
    rows = [[mv, len(g), f3(wmean(g.cast_lift, g.wt)), f3u(wmean(g.played_rate, g.wt)),
             f3(wmean(g.d, g.wt)), f3(wmean(g.play_score, g.wt))] for mv, g in mv_rows(G)]
    rep.table(rows, ["MV", "cards", "mean cast_lift", "mean played_rate", "mean d",
                     "mean play_score"])


def by_class(rep: Report, G: pd.DataFrame) -> None:
    rep.say("cast_lift by class (weighted means; corpus row for reference):")
    classes = [("corpus", np.ones(len(G), dtype=bool))]
    classes += [(lab, G[col] == 1) for lab, col in CLASS_FLAGS]
    rows = []
    for lab, sel in classes:
        g = G[np.asarray(sel)]
        if len(g) < MIN_CLASS_CARDS:
            continue
        rows.append([lab, len(g), f3(wmean(g.cast_lift, g.wt)),
                     f3(wmean(g.d, g.wt)), f3u(wmean(g.played_rate, g.wt)),
                     f3(wmean(g.play_score, g.wt)), f3u(wmean(g.mv, g.wt))])
    rep.table(rows, ["class", "cards", "cast_lift", "d", "played_rate", "play_score",
                     "mean MV"])


def nested_r2(rep: Report, G: pd.DataFrame) -> None:
    rep.say("Is cast_lift a re-encoding of (play_score, MV, played_rate)? "
            "Nested WLS R² for predicting cast_lift:")
    G["inv_pr"] = 1.0 / np.clip(G.played_rate, MIN_PLAYED_RATE, 1)
    rows = []
    prev = 0.0
    for lab, cols in NESTED:
        X = np.column_stack([np.ones(len(G))] + [G[c].to_numpy(dtype=float) for c in cols])
        r2 = wls(X, G.cast_lift, G.wt).r2
        algebraic = "algebraic" in lab
        rows.append([lab, f"{r2:.4f}", "—" if algebraic else f"{r2 - prev:+.4f}",
                     f"{np.sqrt(max(0, 1 - r2)) * G.cast_lift.std():.4f}"])
        if not algebraic:
            prev = r2
    rep.table(rows, ["predictors of cast_lift", "weighted R²", "ΔR²",
                     "residual SD"])


def cast_lift_anatomy(rep: Report, C: pd.DataFrame) -> None:
    """(g) what cast_lift tracks, by MV and class, and whether it is a
    re-encoding of play_score, MV and played_rate."""
    rep.say("## g. cast_lift anatomy (R4)")
    rep.say()
    G = C[C.n_played >= MIN_PLAYED].copy()
    G = G[(G.n_in_deck - G.n_played) >= MIN_PLAYED]
    rep.say(f"Cards with ≥ {MIN_PLAYED} played and ≥ {MIN_PLAYED} not-played observations: "
            f"{len(G):,}. "
            f"Weighted mean cast_lift = **{wmean(G.cast_lift, G.wt):+.4f}** "
            f"(p_play {wmean(G.p_play, G.wt):.4f} vs p_dead "
            f"{wmean(G.p_dead, G.wt):.4f}).")
    rep.say()
    rows = [[name, f"{wcorr(G.cast_lift, G[col], G.wt):+.3f}"] for name, col in CORRELATES]
    rep.table(rows, ["vs", "weighted Pearson r"])
    by_mv(rep, G)
    by_class(rep, G)
    nested_r2(rep, G)
