"""The per-feature channel regressions sections b, c and h read: a feature's
WLS coefficient on each channel over the MV and creature controls, and its
unadjusted difference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import probe_lib as pl
from _lib.stats import weighted_mean as wmean
from _lib.stats import wls

CREATURES_ONLY = "creatures only"
MV_BUCKETS = ["mv_b1", "mv_b2", "mv_b3"]
FEATURES = [
    ("flying", "kw_flying", CREATURES_ONLY),
    ("creature (vs noncreature)", "is_creature", "all"),
    ("MV 3-4 (base 0-2)", "mv_b1", "all"),
    ("MV 5-6 (base 0-2)", "mv_b2", "all"),
    ("MV 7+ (base 0-2)", "mv_b3", "all"),
    ("unconditional removal", "ph_uncond_removal", "all"),
    ("combat trick", "combat_trick", "all"),
    ("mana rock (noncreature nonland artifact {T}: add)", "mana_rock", "all"),
    ("sweeper", "ph_sweeper", "all"),
    ("counterspell", "ph_counterspell", "all"),
    ("morph", "ph_morph", "all"),
    ("token maker", "ph_create_token", "all"),
    ("lifegain", "ph_gain_life", "all"),
    ("card-draw spell (noncreature)", "draw_spell", "all"),
]


def feature_controls(f: pd.DataFrame, col: str, scope: str) -> list[np.ndarray]:
    """The intercept and the controls of feature ``col``: an MV bucket is
    fitted against the other buckets (and creature-ness outside creatures);
    any other feature against MV, MV² and creature-ness, unless it is one."""
    ctrl = [np.ones(len(f))]
    if not col.startswith("mv_b"):
        return ctrl + pl.mv_controls(f, creature=scope != CREATURES_ONLY and col != "is_creature")
    ctrl += [f[other].to_numpy(dtype=float) for other in MV_BUCKETS if other != col]
    if scope != CREATURES_ONLY:
        ctrl.append(f.is_creature.fillna(0).to_numpy(dtype=float))
    return ctrl


def channel_effects(frame: pd.DataFrame, col: str, scope: str, chan_cols) -> dict:
    """Per channel in ``chan_cols``, the feature's ``(coefficient, HC0 SE)`` and
    (``<channel>_raw``) its weighted mean difference without controls; plus the
    cards carrying it (``n_feat``) and the cards fitted (``n``)."""
    f = frame[frame.is_creature == 1] if scope == CREATURES_ONLY else frame
    x = f[col].astype(float).to_numpy()
    X = np.column_stack(feature_controls(f, col, scope) + [x])
    out = {"n_feat": int(np.nansum(x)), "n": len(f)}
    wt = f.wt.to_numpy(dtype=float)
    for ch in chan_cols:
        y = f[ch].to_numpy(dtype=float)
        fit = wls(X, y, wt)
        out[ch] = (fit.beta[-1], fit.se[-1])
        sel = np.isfinite(y) & (x == 1)
        sel0 = np.isfinite(y) & (x == 0)
        out[ch + "_raw"] = (wmean(y[sel], wt[sel]) - wmean(y[sel0], wt[sel0]))
    return out
