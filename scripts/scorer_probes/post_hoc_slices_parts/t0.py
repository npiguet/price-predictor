"""Section ``t0``: the builders' scores in ``t0_decks.csv``: score by builder,
within-set Spearman of the deck features, per-set offsets, the dynamic-range
split and duplicates against score."""

from __future__ import annotations

import argparse

import pandas as pd

FEATURES = ["mean_play_score", "n_colors", "n_creatures", "n_removal", "n_flying",
            "avg_mv", "n_instant", "n_sorcery", "n_carddraw", "n_dupes",
            "n_nonbasic_lands", "sum_power", "n_cards", "mean_played_rate",
            "splash_pips"]
MIN_SET_DECKS = 30       # a set's decks of one builder, for a within-set rank
MIN_OFFSET_DECKS = 20    # a set's forge-best decks, for its mean score
N_EXTREME_SETS = 5


def set_decks(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """The builder's decks in the sets where it has ``MIN_SET_DECKS`` of them."""
    return df[df.method == method].groupby("set_code").filter(
        lambda g: len(g) >= MIN_SET_DECKS).copy()


def centred_rank(s: pd.Series) -> pd.Series:
    return (s.rank() - s.rank().mean()) / max(s.rank().std(), 1e-9)


def print_within_set(df: pd.DataFrame) -> None:
    for m in ["forge-best", "random", "gen4-512"]:
        sub = set_decks(df, m)
        sub["z"] = sub.groupby("set_code")["score"].transform(centred_rank)
        c = sub[FEATURES + ["z"]].dropna().corr(method="spearman")["z"].drop("z")
        print(f"\n=== within-set Spearman, method={m} (n={len(sub)}) ===")
        print(c.sort_values(key=abs, ascending=False).round(3))


def print_set_offsets(df: pd.DataFrame) -> None:
    forge = df[df.method == "forge-best"]
    s = forge.groupby("set_code")["score"].agg(["mean", "count"])
    s = s[s["count"] >= MIN_OFFSET_DECKS].sort_values("mean")
    print(f"\n=== forge-best mean score by set (n>={MIN_OFFSET_DECKS}): "
          f"bottom/top {N_EXTREME_SETS} ===")
    print(s.head(N_EXTREME_SETS).round(2))
    print(s.tail(N_EXTREME_SETS).round(2))
    print("spread of set means:", round(s["mean"].max() - s["mean"].min(), 2),
          "| within-set std:",
          round(forge.groupby("set_code")["score"].std().mean(), 2))


def print_dynamic_range(df: pd.DataFrame) -> None:
    m = df.groupby("method")["score"].mean()
    print("\n=== dynamic-range split ===")
    print("span random->gen5:", round(m["gen5"] - m["random"], 2),
          "| random->forge-best:", round(m["forge-best"] - m["random"], 2),
          "| forge-best->gen5:", round(m["gen5"] - m["forge-best"], 2))


def print_duplicates(df: pd.DataFrame) -> None:
    print("\n=== duplicates vs score, within set ===")
    for meth in ["forge-best", "gen4-512", "random"]:
        sub = set_decks(df, meth)
        sub["z"] = sub.groupby("set_code")["score"].transform(lambda s: s.rank(pct=True))
        print(meth, round(sub[["n_dupes", "z"]].corr(method="spearman").iloc[0, 1], 3),
              "| mean dupes:", round(sub.n_dupes.mean(), 2))


def run(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.t0_decks)
    print("=== score by method ===")
    print(df.groupby("method")["score"].agg(["mean", "std", "count"]).round(3))
    print_within_set(df)
    print_set_offsets(df)
    print_dynamic_range(df)
    print_duplicates(df)
