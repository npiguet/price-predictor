"""Section e: per-set score against the sets' gold and pip density."""

from __future__ import annotations

import numpy as np
import pandas as pd
from _lib.stats import wcorr

from l_analyze_parts.report import SD_PLAY_SCORE, Report, f3

MIN_SET_GAMES = 500
N_EXTREME_SETS = 12  # sets shown at each end of the table


def set_frame(meta: dict) -> tuple[pd.DataFrame, float]:
    """The sets with ``MIN_SET_GAMES`` games, best score first, with their
    score, densities and centred score; and the corpus-wide score."""
    keys = list(meta["set_den"])
    sets = pd.DataFrame({
        "set": keys,
        "num": [meta["set_num"][k] for k in keys],
        "den": [meta["set_den"][k] for k in keys],
        "games": [meta["set_games"][k] for k in keys],
        "gold": [meta["set_gold"][k] for k in keys],
        "pips": [meta["set_pips"][k] for k in keys],
    })
    sets["score"] = sets.num / sets.den
    sets["gold_density"] = sets.gold / sets.den
    sets["pip_density"] = sets.pips / sets.den
    grand = sets.num.sum() / sets.den.sum()
    sets["score_c"] = sets.score - grand
    return sets[sets.games >= MIN_SET_GAMES].sort_values("score", ascending=False), grand


def r(a, b) -> float:
    return np.corrcoef(a, b)[0, 1]


def density_sentence(sets: pd.DataFrame) -> str:
    """Set score against gold and pip density: Pearson, games-weighted,
    Spearman, and without the set of highest gold density."""
    gold_top = sets.set[sets.gold_density.idxmax()] if len(sets) else "—"
    noarb = sets[sets.set != gold_top]
    rk = sets[["score", "gold_density", "pip_density"]].rank()
    return (f"r(set score, gold density) = "
            f"**{r(sets.score, sets.gold_density):+.3f}** (games-weighted "
            f"{wcorr(sets.score, sets.gold_density, sets.games):+.3f}; Spearman "
            f"{r(rk.score, rk.gold_density):+.3f}; excluding the "
            f"highest-gold-density set {gold_top} "
            f"{r(noarb.score, noarb.gold_density):+.3f}); "
            f"r(set score, pip density) = "
            f"**{r(sets.score, sets.pip_density):+.3f}** (games-weighted "
            f"{wcorr(sets.score, sets.pip_density, sets.games):+.3f}; Spearman "
            f"{r(rk.score, rk.pip_density):+.3f}; ex-{gold_top} "
            f"{r(noarb.score, noarb.pip_density):+.3f}). ")


def set_scores(rep: Report, meta: dict) -> None:
    """(e) per-set score against the sets' gold and pip density."""
    rep.say("## e. Set-level castability story")
    rep.say()
    sets, grand = set_frame(meta)
    rep.say(f"{len(sets)} sets with ≥ {MIN_SET_GAMES} games. "
            f"Per-set score = Σ_cards[(played∧win) − (played∧loss)] / Σ in-deck obs "
            f"— the corpus-level analogue of score_overall. {int((sets.score > 0).sum())} "
            f"of the {len(sets)} sets are positive (winners cast "
            f"{meta['sum_played_winner'] / meta['n_games']:.3f} distinct cards a game, "
            f"losers {meta['sum_played_loser'] / meta['n_games']:.3f}: A5); the "
            f"corpus-wide value is {grand:+.4f}, and the `centred` column subtracts it.")
    rep.say()
    rep.say(density_sentence(sets)
            + f"SD across sets of set score = {sets.score.std():.4f} "
            f"({sets.score.std() / SD_PLAY_SCORE:.2f}σ of the per-card label SD); "
            f"range {sets.score.min():+.4f} … {sets.score.max():+.4f}.")
    rep.say()
    ext = pd.concat([sets.head(N_EXTREME_SETS), sets.tail(N_EXTREME_SETS)])
    rows = [[s.set, f"{s.games:,}", f3(s.score), f3(s.score_c),
             f"{s.score_c / SD_PLAY_SCORE:+.2f}",
             f"{s.gold_density:.4f}", f"{s.pip_density:.4f}"]
            for s in ext.itertuples()]
    rep.table(rows, ["set", "games", "set score", "centred", "σ (centred)",
                     "gold density", "pip density"])
