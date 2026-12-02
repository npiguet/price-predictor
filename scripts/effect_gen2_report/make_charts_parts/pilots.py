"""The stage-0 noise pilots: validation measures, cache measures and the value head.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import save, shade

from make_charts_parts.data import csv
from make_charts_parts.style import GEN1_GRAY, INK, INK_SOFT, PURPLE, PURPLE_SOFT, SLATE

#: The three noise ratios piloted, the middle one the reference.
RATIOS = ["0.05", "0.1", "0.2"]
XS = np.arange(3)
#: The validation measures read at epoch 3, each with its label and marker.
VALIDATION = [("card-disjoint loss, epoch 3", "card-disjoint loss", "o"),
              ("game-disjoint loss, epoch 3", "game-disjoint loss", "s"),
              ("gate F1, epoch 3", "the affected gate's F1", "D"),
              ("zone accuracy, epoch 3", "zone accuracy", "^")]
#: The cache measures: gate3.csv's column, the panel's title, and a limit if it has one.
CACHE = [("top_component_share", "top component's share\nof e's variance", 0.30,
          "gate 3's limit"),
         ("participation_ratio", "participation ratio of e", None, None),
         ("mean_pairwise_cosine", "mean pairwise cosine of e", None, None)]


def values_above(ax, xs, ys) -> None:
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:g}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.6)


def draw_validation(ax, p: pd.DataFrame) -> None:
    """Each validation measure as a change from ratio 0.1, a ±2% band shaded."""
    for k, (row, label, marker) in enumerate(VALIDATION):
        v = p.loc[row, [f"ratio {r}" for r in RATIOS]].astype(float).values
        change = 100 * (v / v[1] - 1)
        ax.plot(XS + (k - 1.5) * 0.04, change, marker=marker, ms=5, lw=1.2,
                color=[PURPLE, PURPLE_SOFT, SLATE, GRAY][k], label=label)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhspan(-2, 2, color="#f0f0f0", lw=0, zorder=0)
    ax.set_ylim(-6, 6)
    ax.set_ylabel("% change from ratio 0.1")
    ax.set_title("validation, epoch 3", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", ncol=1)
    ax.text(2.25, -5.6, "grey band: ±2%", fontsize=7.5, color=INK_SOFT, ha="right")


def draw_cache_measure(ax, g3: pd.DataFrame, spec: tuple) -> None:
    """One cache measure per ratio, gen-1's shipped cache dashed, and its limit if any."""
    col, label, limit, limit_label = spec
    v = [g3.loc[f"noise pilot {r}", col] for r in RATIOS]
    ax.plot(XS, v, color=PURPLE, lw=1.4, marker="o", ms=6, zorder=3)
    gen1 = g3.loc["gen-1", col]
    ax.axhline(gen1, color=GEN1_GRAY, lw=1.0, ls="--")
    ax.text(2.3, gen1, f"gen-1's cache\n{gen1:g}", fontsize=7.3, color=GEN1_GRAY, ha="right",
            va="bottom")
    if limit is not None:
        ax.axhline(limit, color=INK, lw=1.0)
        ax.text(2.3, 0.02, f"solid line: {limit_label}, {limit:.2f}", fontsize=7.3,
                color=INK, va="bottom", ha="right")
    values_above(ax, XS, v)
    ax.set_ylim(0, max(max(v), gen1, limit or 0) * 1.3)
    ax.set_title(label, fontsize=10)


def draw_value_head(ax, p: pd.DataFrame) -> None:
    """The value head's training loss per ratio."""
    v = p.loc["value-head training loss, epoch 3", [f"ratio {r}" for r in RATIOS]].astype(float)
    ax.plot(XS, v.values, color=PURPLE, lw=1.4, marker="o", ms=6)
    values_above(ax, XS, v.values)
    ax.set_ylim(0, 2.6)
    ax.set_title("value-head training loss,\nepoch 3", fontsize=10)


def noise_pilot() -> None:
    """The three stage-0 pilots: validation measures as a change from ratio 0.1, then the
    cache measures and the value head beside gen-1's shipped cache."""
    p = csv("noise_pilot.csv").set_index("measure")
    g3 = csv("gate3.csv").set_index("checkpoint")
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.9),
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1], "wspace": 0.42})
    draw_validation(axes[0], p)
    for ax, spec in zip(axes[1:4], CACHE):
        draw_cache_measure(ax, g3, spec)
    draw_value_head(axes[4], p)
    for ax in axes:
        ax.set_xticks(XS, RATIOS)
        ax.set_xlim(-0.4, 2.4)
        ax.set_xlabel("noise ratio")
        ax.grid(axis="x", visible=False)
        ax.axvspan(0.75, 1.25, color=shade(PURPLE, 0.1), lw=0, zorder=0)
    fig.suptitle("Noise pilots, three epochs on gen-1's corpus: the losses differ by about 2%, "
                 "while ratio 0.1 (shaded) gives e the smallest top\ncomponent and the most "
                 "directions, 0.2 breaks gate 3's limit, and the value head worsens as the "
                 "noise grows", x=0.01, ha="left", y=1.08)
    save(fig, "noise-pilot")
