"""The table every section reads: the mediation aggregate joined to the card
feature table and the Forge hints, with the derived columns."""

from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
from mediation_table import Stratum, draw_score, stratum_scores

from l_analyze_parts.report import K


def joined_tables(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``(df, med, meta)``: the aggregate's cards with the card table's and the
    hint table's columns, the aggregate's cards as written, and its meta."""
    with open(args.mediation_table, "rb") as f:
        d = pickle.load(f)
    med, meta = d["cards"], d["meta"]
    feat = pd.read_pickle(args.card_table)
    featcols = [c for c in feat.columns if c not in med.columns] + ["card_name"]
    df = med.merge(feat[featcols], on="card_name", how="left")
    hints = pd.read_csv(args.forge_hints)
    hints = hints.rename(columns={"name": "card_name"})[
        ["card_name", "ai_remove_deck", "draft_rank"]
    ].drop_duplicates("card_name")
    return df.merge(hints, on="card_name", how="left"), med, meta


def add_card_columns(df: pd.DataFrame) -> None:
    """The weight, MV terms and class flags the regressions read."""
    df["wt"] = df.n_in_deck / (df.n_in_deck + K)
    df["mv2"] = df.mv**2
    df["mv_b1"] = ((df.mv >= 3) & (df.mv <= 4)).astype(int)
    df["mv_b2"] = ((df.mv >= 5) & (df.mv <= 6)).astype(int)
    df["mv_b3"] = (df.mv >= 7).astype(int)
    noncreature = 1 - df.is_creature.fillna(0)
    nonland = 1 - df.is_land.fillna(0)
    df["is_nonland_noncreature"] = (noncreature * nonland).astype(int)
    df["draw_spell"] = (df.ph_draw_a_card.fillna(0).astype(int)
                        * noncreature.astype(int) * nonland.astype(int))


def add_matchup_columns(df: pd.DataFrame) -> None:
    """n, score, w, a, b, m and d in the forge-best mirror (fb) and the
    same-forge-method (ff) strata."""
    for tag in ("fb", "ff"):
        df[f"n_{tag}"], df[f"score_{tag}"], _ = stratum_scores(df, Stratum(f"{tag}_"))
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"w_{tag}"] = df[f"{tag}_wins_in_deck"] / df[f"n_{tag}"]
            a = df[f"{tag}_wins_played"] / df[f"{tag}_wins_in_deck"]
            b = df[f"{tag}_losses_played"] / df[f"{tag}_losses_in_deck"]
        df[f"a_{tag}"], df[f"b_{tag}"] = a, b
        df[f"m_{tag}"] = (a + b) / 2
        df[f"d_{tag}"] = a - b


def add_length_columns(df: pd.DataFrame, n_buckets: int) -> None:
    """n, score and played rate in each game-length bucket of gl, og and tg."""
    for pre in ("gl", "og", "tg"):
        for b_ in range(n_buckets):
            df[f"n_{pre}{b_}"], df[f"score_{pre}{b_}"], df[f"pr_{pre}{b_}"] = stratum_scores(
                df, Stratum(f"{pre}{b_}_"))


def add_half_columns(df: pd.DataFrame) -> None:
    """Per split half: n, score, played rate, the play and draw scores and
    their difference."""
    for h in (0, 1):
        pre = f"h{h}_"
        df[f"{pre}n"], df[f"{pre}score"], df[f"{pre}played_rate"] = stratum_scores(
            df, Stratum(pre))
        df[f"{pre}np"], df[f"{pre}play_score"], _ = stratum_scores(df, Stratum(pre, "_play"))
        df[f"{pre}draw_score"] = draw_score(df, Stratum(pre))
        df[f"dif{h}"] = df[f"{pre}play_score"] - df[f"{pre}draw_score"]


def load(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``(df, med, meta)``: the aggregate joined to the card and hint tables,
    with every derived column the sections read."""
    df, med, meta = joined_tables(args)
    add_card_columns(df)
    add_matchup_columns(df)
    add_length_columns(df, len(meta["len_bucket_labels"]))
    add_half_columns(df)
    return df.copy(), med, meta  # copy de-fragments the wide column build-out
