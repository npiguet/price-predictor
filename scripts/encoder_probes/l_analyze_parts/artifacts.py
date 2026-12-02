"""Section a: the |score| ≤ played_rate ceiling, the MV ratio, build-method
win rates, opponent assignment and the winner/loser cast gap."""

from __future__ import annotations

import pandas as pd
from _lib.stats import weighted_mean as wmean

from l_analyze_parts.report import Corpus, Report, f3, mv_rows

PLAYED_RATE_BINS = [0, .05, .10, .15, .20, .30, .40, .50, .60, .80, 1.001]
MIN_METHOD_GAMES = 2000  # side-level games for a build method's win rate


def ceiling(rep: Report, df: pd.DataFrame) -> None:
    viol = (df.score_overall.abs() > df.played_rate + 1e-12).sum()
    rep.say(f"**A1 ceiling** `|score| ≤ played_rate`: violations = **{viol}** / "
            f"{df.score_overall.notna().sum():,} cards (the definitions allow none: "
            "|wp − lp| ≤ wp + lp).")
    rep.say()


def played_rate_bins(rep: Report, C: pd.DataFrame) -> None:
    rows = []
    for b_, g in C.groupby(pd.cut(C.played_rate, PLAYED_RATE_BINS, right=False), observed=True):
        rows.append([
            str(b_), len(g), f"{g.played_rate.mean():.3f}",
            f"{g.score_overall.abs().max():.4f}",
            f"{g.score_overall.std():.4f}",
            f"{g.score_play.std():.4f}",
        ])
    rep.table(rows, ["played_rate bin", "n cards", "mean played_rate",
                     "max |score|", "SD(score_overall)", "SD(score_play)"])


def heteroscedasticity(rep: Report, C: pd.DataFrame) -> None:
    lo = C[C.played_rate < .05].score_overall.std()
    top = C[C.played_rate >= .80]
    hi = top.score_overall.std()
    mid_bin = C[(C.played_rate >= .50) & (C.played_rate < .60)]
    mid = mid_bin.score_overall.std()
    rep.say(f"Heteroscedasticity: SD(score) = {lo:.4f} in the bottom played_rate bin "
            f"vs {hi:.4f} in the top — a **{hi / lo:.0f}×** spread (the top bin holds "
            f"{len(top):,} cards; against the [0.5,0.6) bin, {len(mid_bin):,} cards at "
            f"{mid:.4f}, it is {mid / lo:.0f}×). Low-played_rate classes are "
            "algebraically barred from expressing a large score.")
    rep.say()


def mv_ratio(rep: Report, C: pd.DataFrame) -> None:
    rep.say("**A4 game-length certification** — score/played_rate ratio by mana value:")
    rows = []
    for mv, g in mv_rows(C):
        pr = wmean(g.played_rate, g.wt)
        rows.append([mv, len(g), f"{pr:.3f}", f3(wmean(g.score_overall, g.wt)),
                     f3(wmean(g.score_overall, g.wt) / pr), f3(wmean(g.score_play, g.wt) / pr)])
    rep.table(rows, ["MV", "n cards", "mean played_rate", "mean score_overall",
                     "score/played_rate", "score_play/played_rate"])


def method_win_rates(rep: Report, meta: dict) -> None:
    rep.say("**A2 build-method win rates** (per game, side-level):")
    wins, losses = meta["method_wins"], meta["method_losses"]
    games = {k: wins.get(k, 0) + losses.get(k, 0) for k in wins}
    rows = [[k, f"{games[k]:,}", f"{wins[k] / games[k]:.4f}"]
            for k in sorted(wins, key=lambda x: -(wins.get(x, 0) + losses.get(x, 0)))
            if games[k] >= MIN_METHOD_GAMES]
    rep.table(rows, ["build method", "games (side-level)", "win rate"])
    wrs = {k: wins.get(k, 0) / max(1, games[k]) for k in wins if games[k] >= MIN_METHOD_GAMES}
    rep.say(f"Selection span across methods: {min(wrs.values()):.3f} … "
            f"{max(wrs.values()):.3f} win rate "
            f"= {(max(wrs.values()) - min(wrs.values())):.3f} in w units.")
    rep.say()


def opponents(pair_counts: dict) -> dict[str, dict[str, int]]:
    """Per build method, the side-games it played against each method."""
    opp: dict[str, dict[str, int]] = {}
    for k, c in pair_counts.items():
        a, b_ = k.split("|", 1)
        for me, you in ((a, b_), (b_, a)):
            opp.setdefault(me, {}).setdefault(you, 0)
            opp[me][you] += c
    return opp


def random_opponents(rep: Report, meta: dict) -> None:
    rep.say("**A3 opponent assignment** — who `random` decks face:")
    opp = opponents(meta["pair_counts"])
    if "random" in opp:
        tot_r = sum(opp["random"].values())
        nonrand = sum(v for k, v in opp["random"].items() if k != "random")
        forge = sum(v for k, v in opp["random"].items() if k.startswith("forge"))
        rep.say(f"`random` side-games: {tot_r:,}; opponent is not `random` in "
                f"**{nonrand / tot_r:.1%}**, a forge builder in **{forge / tot_r:.1%}**.")
    rep.say()


def cast_gap_and_means(rep: Report, C: pd.DataFrame, meta: dict) -> None:
    rep.say(f"**Winner vs loser mean distinct cards played**: "
            f"**{meta['sum_played_winner'] / meta['n_games']:.3f}** vs "
            f"**{meta['sum_played_loser'] / meta['n_games']:.3f}** "
            f"(+{meta['sum_played_winner'] / meta['sum_played_loser'] - 1:.1%}).")
    rep.say()
    rep.say(f"Corpus weighted means: w = {wmean(C.w, C.wt):.4f}, "
            f"m = {wmean(C.m, C.wt):.4f}, d = {wmean(C.d, C.wt):+.4f}, "
            f"score_overall = {wmean(C.score_overall, C.wt):+.4f}, "
            f"score_play = {wmean(C.score_play, C.wt):+.4f}, "
            f"cast_lift = {wmean(C.cast_lift, C.wt):+.4f}.")
    rep.say()


def artifacts(rep: Report, corpus: Corpus) -> None:
    rep.say("## a. Artifact verification at full scale")
    rep.say()
    ceiling(rep, corpus.df)
    played_rate_bins(rep, corpus.C)
    heteroscedasticity(rep, corpus.C)
    mv_ratio(rep, corpus.C)
    method_win_rates(rep, corpus.meta)
    random_opponents(rep, corpus.meta)
    cast_gap_and_means(rep, corpus.C, corpus.meta)
