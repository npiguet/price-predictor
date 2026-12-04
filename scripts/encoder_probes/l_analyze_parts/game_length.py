"""Section d: game-length mediation of the MV and pip gradients (R9)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from _lib.stats import weighted_mean as wmean
from _lib.stats import wls

from l_analyze_parts.report import SD_PLAY_SCORE, Corpus, K, Report, f3, f3u

MIN_BUCKET_N = 30  # a card's observations in a bucket, for that bucket's fit
GRADIENTS = (("MV", "mv"), ("total coloured pips", "pips_total"))


@dataclass(frozen=True)
class Strata:
    """One stratification: column prefix, bucket labels, description."""

    pre: str
    labels: list[str]
    desc: str

    def bucket(self, C: pd.DataFrame, b_: int) -> tuple[pd.DataFrame, str]:
        """The cards with ``MIN_BUCKET_N`` observations in bucket ``b_``, and
        the bucket's count column."""
        n_col = f"n_{self.pre}{b_}"
        return C[C[n_col] >= MIN_BUCKET_N], n_col


def strata(meta: dict) -> list[Strata]:
    LB, TB = meta["len_bucket_labels"], meta["tot_bucket_labels"]
    return [
        Strata("gl", LB, "owning side's distinct cards played"),
        Strata("og", LB, "OPPONENT's distinct cards played"),
        Strata("tg", TB, "both sides' distinct cards played (whole-game length)"),
    ]


def slope_fit(x: pd.Series, y: pd.Series, w: pd.Series):
    return wls(np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)]), y, w)


@dataclass
class Pooled:
    """The observation-weighted sums of a stratification's bucket slopes."""

    num: float = 0.0
    den: float = 0.0
    numn: float = 0.0


def bucket_rows(C: pd.DataFrame, st: Strata, xcol: str, overall: float) -> list:
    """Per bucket, the slope row; then the pooled within-bucket row."""
    rows, pool = [], Pooled()
    for b_ in range(len(st.labels)):
        sub, n_col = st.bucket(C, b_)
        fit = slope_fit(sub[xcol], sub[f"score_{st.pre}{b_}"], sub[n_col] / (sub[n_col] + K))
        slope = fit.beta[1]
        tot_obs = float(sub[n_col].sum())
        prb = wmean(sub[f"pr_{st.pre}{b_}"], sub[n_col])
        pool.num += slope * tot_obs
        pool.numn += slope / prb * tot_obs
        pool.den += tot_obs
        rows.append([f"{st.pre} bucket {st.labels[b_]}", f"{int(tot_obs):,} obs",
                     f"{slope:+.5f} ({fit.se[1]:.5f})",
                     f"{slope / overall * 100:.0f}%",
                     f"{slope / prb:+.5f}"])
    rows.append([f"**pooled within-bucket ({st.desc})**", f"{int(pool.den):,} obs",
                 f"**{pool.num / pool.den:+.5f}**",
                 f"**{pool.num / pool.den / overall * 100:.0f}%**",
                 f"**{pool.numn / pool.den:+.5f}**"])
    return rows


def gradient_table(rep: Report, corpus: Corpus, xname: str, xcol: str) -> None:
    C, meta = corpus.C, corpus.meta
    fit = slope_fit(C[xcol], C.score_overall, C.wt)
    overall = fit.beta[1]
    pr_all = wmean(C.played_rate, C.wt)
    rows = [["**unstratified**", f"{meta['n_games']:,} games",
             f"{overall:+.5f} ({fit.se[1]:.5f})", "100%",
             f"{overall / pr_all:+.5f}"]]
    for st in strata(meta):
        rows += bucket_rows(C, st, xcol, overall)
    rep.say(f"**{xname} → score gradient**")
    rep.table(rows, ["stratum", "size", "slope per unit (HC0 SE)",
                     "share of unstratified slope",
                     "slope ÷ bucket mean played_rate (A1-normalised)"])


def bucket_profile(rep: Report, C: pd.DataFrame, st: Strata) -> None:
    rows = []
    for b_ in range(len(st.labels)):
        sub, n_col = st.bucket(C, b_)
        rows.append([st.labels[b_], f"{int(sub[n_col].sum()):,}", len(sub),
                     f3(wmean(sub[f"score_{st.pre}{b_}"], sub[n_col])),
                     f3u(wmean(sub[f"pr_{st.pre}{b_}"], sub[n_col])),
                     f3u(wmean(sub.mv, sub[n_col]))])
    rep.say(f"Bucket profile — {st.desc}:")
    rep.table(rows, ["bucket", "card-observations", "cards",
                     "mean score in bucket", "mean played_rate in bucket",
                     "obs-weighted mean MV"])


def game_length(rep: Report, corpus: Corpus) -> None:
    """(d) game-length mediation of the MV and pip gradients."""
    C = corpus.C
    rep.say("## d. Game-length mediation of the MV and pip gradients (R9)")
    rep.say()
    rep.say("Three stratifications of the same games, from most to least endogenous: "
            "`gl` = the **owning side's** distinct cards played (the requested "
            "proxy, but partly downstream of the card's own castability); `og` = the "
            "**opponent's** count (a game-length proxy not conditioned on the "
            "owner's own mana development); `tg` = both sides summed (whole-game "
            "length). The last column divides each slope by that bucket's mean "
            "played_rate, which removes the A1 ceiling rescaling — short games cap "
            "|score| simply because fewer cards get cast.")
    rep.say()
    for xname, xcol in GRADIENTS:
        gradient_table(rep, corpus, xname, xcol)
    mvslope = wls(np.column_stack([np.ones(len(C)), C.mv]), C.score_overall, C.wt).beta[1]
    rep.say(f"For scale: 1 MV point at the unstratified slope is "
            f"{abs(mvslope) / SD_PLAY_SCORE:.2f}σ of play_score SD; "
            f"MV 0→8 spans {abs(mvslope) * 8 / SD_PLAY_SCORE:.2f}σ.")
    rep.say()
    for st in strata(corpus.meta):
        bucket_profile(rep, C, st)
