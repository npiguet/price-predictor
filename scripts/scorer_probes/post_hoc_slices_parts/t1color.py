"""Section ``t1color``: the on/off-color decomposition of ``t1_add_deltas.csv``
and its multi-face slice."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

HIGH_Q = 0.05          # a high-quality add: shrunk_play_score at least this


def print_on_off_color(nonlands: pd.DataFrame) -> None:
    for oc in [True, False]:
        s = nonlands[nonlands.on_color == oc]
        hq = s[s.q >= HIGH_Q]
        print(f"nonland card adds on_color={oc}: n={len(s)} mean={s.delta_add.mean():+.3f}"
              f" frac>0={100 * (s.delta_add > 0).mean():.1f}%"
              f" | high-q: mean={hq.delta_add.mean():+.3f}"
              f" frac>0={100 * (hq.delta_add > 0).mean():.1f}%")
    s = nonlands[nonlands.on_color.eq(1) & nonlands.q.notna()]
    print("on-color nonland cards corr(delta_add, q) =",
          round(np.corrcoef(s.delta_add, s.q)[0, 1], 3))


def run(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.t1_deltas)
    print_on_off_color(df[df.is_land.eq(0)])
    onc = df[df.is_land.eq(0) & df.on_color.eq(1)]
    for mf in [False, True]:
        g = onc[onc.is_multiface == mf]
        print(f"on-color nonland card adds, multiface={mf}: n={len(g)}"
              f" mean={g.delta_add.mean():+.3f} mean q={g.q.mean():+.4f}")
