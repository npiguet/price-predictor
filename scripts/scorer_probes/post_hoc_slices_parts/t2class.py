"""Section ``t2class``: card-class slices of ``t2_card_values.csv`` (tricks,
counterspells, removal split, planeswalkers, vehicles, token-makers, X-cost,
hybrid), planeswalkers against creatures of their mana value, and the
text-length partial regression."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from _lib.stats import ols
from scorer_probes.card_store import CardStore

PW_MV_BANDS = [(3, 5), (5, 9)]
MIN_PW = 5             # planeswalkers in a band, for its line


def card_values(args: argparse.Namespace) -> pd.DataFrame:
    """The nonland cards with a swap value, joined to their card classes."""
    df = pd.read_csv(args.card_values)
    df = df[df.v_swap.notna()].copy()
    df = pd.concat([df, CardStore(args.cards_path).class_frame(df.name)], axis=1)
    return df[df.det_is_land == 0]


def print_classes(base: pd.DataFrame) -> None:
    def grp(mask, label):
        g = base[mask]
        print(f"{label:34s} n={len(g):5d}  v_swap={g.v_swap.mean():+.3f}"
              f"  score_play={g.shrunk_score_play.mean():+.3f}  mv={g.mv.mean():.1f}")

    grp(base.is_trick, "combat trick")
    grp(base.is_counter, "counterspell")
    grp(base.is_instant.eq(1) & ~base.is_trick & ~base.is_counter & base.is_removal.eq(1),
        "instant removal")
    grp(base.is_sorcery.eq(1) & base.is_removal.eq(1), "sorcery removal")
    grp(base.is_pw, "planeswalker")
    grp(base.is_vehicle, "vehicle")
    grp(base.makes_tokens & base.is_creature.eq(0), "noncreature token-maker")
    grp(base.x_cost, "X-cost spell")
    grp(base.hyb, "hybrid-mana card")
    grp(base.is_creature.eq(1), "ALL creatures")
    grp(base.is_creature.eq(0), "ALL noncreature spells")


def print_planeswalkers(base: pd.DataFrame) -> None:
    pw = base[base.is_pw]
    for lo, hi in PW_MV_BANDS:
        p = pw[(pw.mv >= lo) & (pw.mv < hi)]
        c = base[base.is_creature.eq(1) & (base.mv >= lo) & (base.mv < hi)]
        if len(p) >= MIN_PW:
            print(f"  PW mv[{lo},{hi}): n={len(p)} v={p.v_swap.mean():+.3f}"
                  f"  vs creatures {c.v_swap.mean():+.3f}")


def print_text_length(base: pd.DataFrame) -> None:
    sub = base[base.shrunk_score_play.notna()]
    X = np.column_stack([sub.shrunk_score_play, sub.mv, sub.is_creature.astype(float),
                         sub.tok_len])
    fit = ols(np.column_stack([np.ones(len(sub)), (X - X.mean(0)) / X.std(0)]),
              sub.v_swap.values)
    print(f"text-length std beta={fit.beta[4]:+.4f} (t={fit.t[4]:+.1f})"
          f" controlling score_play/mv/is_creature (n={len(sub)})")


def run(args: argparse.Namespace) -> None:
    base = card_values(args)
    print_classes(base)
    print_planeswalkers(base)
    print_text_length(base)
