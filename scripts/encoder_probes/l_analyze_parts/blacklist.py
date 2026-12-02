"""Section h: Forge's AI:RemoveDeck blacklist through the three channels."""

from __future__ import annotations

import pandas as pd
import s_common as S
from _lib.stats import Matching, matched_deficit, wcorr
from _lib.stats import weighted_mean as wmean

from l_analyze_parts.effects import channel_effects
from l_analyze_parts.report import CH, MIN_N, SD_SCORE_PLAY, Report, f3, f3u

MIN_CELL_BLACKLISTED = 5  # blacklisted cards a matching cell needs


def in_sd(c: str, value: float) -> str:
    """A score channel's value in label SDs; the other channels have none."""
    return f"{value / SD_SCORE_PLAY:+.2f}σ" if c.startswith("score") else "—"


def group_table(rep: Report, B: pd.DataFrame) -> None:
    rows = []
    for lab, sel in [("blacklisted", B.ai_remove_deck == 1),
                     ("not blacklisted", B.ai_remove_deck == 0)]:
        g = B[sel]
        rows.append([lab, len(g), f"{g.n_in_deck.median():.0f}",
                     f3u(wmean(g.w, g.wt)), f3u(wmean(g.m, g.wt)),
                     f3(wmean(g.d, g.wt)), f3(wmean(g.score_overall, g.wt)),
                     f3(wmean(g.score_play, g.wt)), f3u(wmean(g.mv, g.wt))])
    rep.table(rows, ["group", "cards", "median n_in_deck", "w", "m", "d",
                     "score_overall", "score_play", "mean MV"])


def matched_table(rep: Report, B: pd.DataFrame) -> None:
    matching = Matching(S.mv_creature_cells(B), (B.ai_remove_deck == 1).to_numpy(),
                        min_class=MIN_CELL_BLACKLISTED)
    rep.say("Matched comparison — exact cells on (MV clipped 0-8) × creature holding "
            f"≥ {matching.min_class} blacklisted and ≥ {matching.min_control} control "
            "cards with a value, cell weights = min(n_black, n_control), then "
            "cell-weighted mean difference:")
    wt = B.wt.to_numpy(dtype=float)
    deficit = {c: matched_deficit(matching, B[c].to_numpy(dtype=float), wt)[0] for c in CH}
    rows = [[c, f3(deficit[c]), in_sd(c, deficit[c])] for c in CH]
    rep.table(rows, ["channel", "matched Δ (blacklisted − control)", "σ"])


def regression_table(rep: Report, B: pd.DataFrame, mbar: float) -> None:
    e = channel_effects(B, "ai_remove_deck", "all", CH)
    rows = [[c, f"{e[c][0]:+.4f}", f"{e[c][1]:.4f}", in_sd(c, e[c][0])] for c in CH]
    rep.say("Regression-controlled (MV, MV², creature):")
    rep.table(rows, ["channel", "Δ (blacklisted − rest)", "HC0 SE", "σ"])
    dw = e["w"][0]
    dd = e["d"][0]
    predtot = 2 * mbar * dw + dd / 2
    rep.say(f"Share of the blacklist's score deficit that is selection (w): "
            f"**{2 * mbar * dw / predtot * 100:.0f}%**; in-game contribution (d): "
            f"**{dd / 2 / predtot * 100:.0f}%**.")
    rep.say()


def draft_rank(rep: Report, B: pd.DataFrame) -> None:
    Bd = B[B.draft_rank.notna()]
    rep.say(f"Bonus — Forge's human draft rank (lower = better) is available for "
            f"{len(Bd):,} of these cards; r(draft_rank, score_overall) = "
            f"{wcorr(Bd.draft_rank, Bd.score_overall, Bd.wt):+.3f}, "
            f"r(draft_rank, w) = {wcorr(Bd.draft_rank, Bd.w, Bd.wt):+.3f}, "
            f"r(draft_rank, d) = {wcorr(Bd.draft_rank, Bd.d, Bd.wt):+.3f}, "
            f"r(draft_rank, m) = {wcorr(Bd.draft_rank, Bd.m, Bd.wt):+.3f}.")
    rep.say()


def blacklist(rep: Report, C: pd.DataFrame, mbar: float) -> None:
    """(h) Forge's AI:RemoveDeck blacklist through the three channels."""
    rep.say("## h. The Forge blacklist channel (AI:RemoveDeck)")
    rep.say()
    B = C[C.ai_remove_deck.notna()].copy()
    rep.say(f"Forge hints joined for {len(B):,} / {len(C):,} cards "
            f"(n_in_deck ≥ {MIN_N}); blacklisted (`AI:RemoveDeck`) = "
            f"{int(B.ai_remove_deck.sum()):,} "
            f"({B.ai_remove_deck.mean():.1%}).")
    rep.say()
    group_table(rep, B)
    matched_table(rep, B)
    regression_table(rep, B, mbar)
    if B.draft_rank.notna().any():
        draft_rank(rep, B)
