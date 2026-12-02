"""Reading the gen-2 record's CSVs, and the measures more than one chart derives from them."""

from __future__ import annotations

from functools import cache

import pandas as pd
from chart_style import DATA


@cache
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def csv(name: str) -> pd.DataFrame:
    """The data file ``name``, read once; each caller gets a copy it may add columns to."""
    return _csv(name).copy()


def by_checkpoint(d: pd.DataFrame) -> pd.DataFrame:
    """``d`` indexed by checkpoint, a checkpoint read twice kept once."""
    d = d.set_index("checkpoint")
    return d[~d.index.duplicated()]


NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                "seventeen", "eighteen", "nineteen", "twenty"]


def number_word(n: int) -> str:
    """``n`` in words up to twenty, for a title that counts what the data holds."""
    return NUMBER_WORDS[n]


def probe_mean() -> pd.Series:
    """Per checkpoint, the mean of the model's own rung-3 score over the game-disjoint probe
    targets, damage taken left out (its rung 3 is rescored as the amount alone)."""
    lad = csv("probe_ladder.csv")
    own = lad[(lad.rung == "3") & (lad.probe == "model") & (lad.target != "damage_taken")
              & (lad.stratum == "game-disjoint")]
    return own.groupby("checkpoint").score.mean()


def grid_errors(grids: pd.DataFrame) -> pd.Series:
    """Per checkpoint, the mean absolute difference of its probe-set damage grid from the
    rule's 0 or 1 over the 64 cells."""
    grid = grids[grids.record_set == "probe set"]
    rule = (grid.damage >= grid.toughness).astype(float)
    return (grid.predicted_death - rule).abs().groupby(grid.checkpoint).mean()


def on_rule(sweep: pd.DataFrame) -> bool:
    """Whether every point of one checkpoint's damage sweep, which sets a damage to a
    toughness-4 target, is on the rule's side of an even chance: below it under 4 damage,
    above it from 4 up."""
    return bool(((sweep.value < 4) == (sweep.prediction < 0.5)).all())


def ping_predictions() -> pd.DataFrame:
    """Predicted death of a toughness-1 creature under each activated 1-damage ping of the
    toughness sweep: a row per checkpoint, a column per ping record."""
    sr = csv("sweep_records.csv")
    meta = csv("toughness_sweep_records.csv")
    pings = meta[(meta.kind == "activated") & (meta.damage == 1)].record
    d = sr[(sr.sweep == "toughness") & sr.record.isin(pings) & (sr.value == 1)]
    return d.pivot(index="checkpoint", columns="record", values="prediction")


def share_at_old_target(who: pd.DataFrame, when: str) -> pd.Series:
    """Per row of ``zone_who.csv``, the share of the predicted cards at the originally
    targeted player, ``when`` being "before" or "after" the target is handed over."""
    targeted = who[f"targeted_{when}"]
    return targeted / (targeted + who[f"other_{when}"])


#: The first run of arm e64 scored first and double strike on the wrong damage step.
WRONG_STEP_CHECKPOINT = "e64 (earlier inputs)"

WRONG_STEP_KEYWORDS = ["first_strike", "double_strike"]


def loss_noise_table() -> pd.DataFrame:
    """Standard deviation of each run's epoch losses around its own five-epoch moving mean.

    Read from epoch 10 on, where every run's trend has flattened; ``run`` × ``metric``.
    """
    ep = csv("epochs.csv")
    rows = []
    for run, d in ep.groupby("run"):
        d = d.sort_values("epoch")
        d = d[d.epoch >= 10]
        if len(d) < 8 or run == "gen-1":
            continue
        for metric in ("card_disjoint", "game_disjoint", "train"):
            trend = d[metric].rolling(5, center=True).mean()
            rows.append(dict(run=run, metric=metric, sd=(d[metric] - trend).dropna().std()))
    return pd.DataFrame(rows).pivot(index="run", columns="metric", values="sd")
