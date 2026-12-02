"""The first arm against gen-1 on the loss terms they share, by epoch and field by field.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import save
from matplotlib.patches import Patch

from make_charts_parts.data import csv
from make_charts_parts.style import EARLIER_GRAY, GEN1_GRAY, INK, INK_SOFT, NO_COPIES_GRAY, PURPLE

#: The epoch of the gen-2 record's field table, the one panel (b) splits.
GAP_EPOCH = 18
FIRST, GEN1 = "e64 (earlier inputs)", "gen-1"
#: Panel (a)'s curves: each run's line style and legend label.
SHARED_LOSS_RUNS = {
    GEN1: (dict(color=GEN1_GRAY, lw=1.8, ls="-", marker="X", ms=4), "gen-1"),
    FIRST: (dict(color=EARLIER_GRAY, lw=1.8, ls=(0, (4, 2)), marker="^", ms=4, mec="#666666"),
            "arm e64 (earlier inputs)"),
    "e64": (dict(color=NO_COPIES_GRAY, lw=1.8, ls="-", marker="^", ms=4, mec="#666666"),
            "arm e64"),
}
#: Panel (b)'s bar colours: gen-2's constant-predictor loss larger, about the same,
#: smaller; and the summed trailing fields.
LARGER, SIMILAR, SMALLER, TRAILING = PURPLE, "#bdbdbd", "#e3a39b", "#e8e8e8"
#: Readable names for the output fields gen1_vs_first_arm names.
FIELD_LABELS = {"gate": "affected gate", "counters_delta_p1p1": "+1/+1 counters",
                "pt_duration": "pt_duration", "zone_outcome": "zone outcome",
                "poison_delta": "poison", "power_delta": "power change",
                "toughness_delta": "toughness change", "life_delta": "life change"}


def constant_predictor_losses(fe: pd.DataFrame) -> pd.Series:
    """Each field's constant-predictor loss on the card-disjoint sample, ``field``.

    The loss and the explained share satisfy loss = constant × (1 − explained / 100),
    and the constant is the same at every epoch, so each epoch gives one estimate and the
    median over epochs absorbs the rounding of the explained share to whole percent.
    Epochs explaining 97% or more, where that rounding dominates, are left out. A field
    whose loss stays under 0.002 at every epoch, or whose explained share is never
    defined, has no labels in practice: 0.
    """
    d = fe.copy()
    d["constant"] = d.card_disjoint_loss / (1 - d.explained_pct / 100)
    d.loc[(d.explained_pct >= 97) | (d.card_disjoint_loss < 0.002), "constant"] = np.nan
    out = d.groupby("field").constant.median()
    by_field = d.groupby("field")
    empty = (by_field.card_disjoint_loss.max() < 0.002) | by_field.explained_pct.apply(
        lambda x: x.isna().all())
    out[empty & out.isna()] = 0.0
    return out


def draw_shared_loss(ax, fe: pd.DataFrame) -> None:
    """Panel (a): the 47 field terms summed, by epoch, for gen-1 and the two first arms."""
    for run, (style, label) in SHARED_LOSS_RUNS.items():
        d = fe[fe.run == run].groupby("epoch").card_disjoint_loss.sum()
        ax.plot(d.index, d.values, label=label, **style)
    ax.axvline(GAP_EPOCH, color=INK_SOFT, lw=0.8, ls=":")
    ax.text(GAP_EPOCH + 0.5, 4.68, f"epoch {GAP_EPOCH}: panel (b)", fontsize=7.8, color=INK_SOFT,
            va="top")
    ax.set_xlim(0, fe[fe.run == GEN1].epoch.max() + 1)
    ax.set_ylim(2.8, 4.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("card-disjoint loss, the 47 output-field terms summed")
    ax.legend(fontsize=8.3, loc="lower left")
    ax.set_title("(a) The shared part of the loss, by epoch", pad=10)


def drawn_alone(field: str, gap: pd.Series) -> bool:
    """Whether a field gets a bar of its own: a gap of 0.01 or more either way, or the
    affected gate, whose constant-predictor loss fell, whatever its gap."""
    return abs(gap[field]) >= 0.01 or field == "gate"


def gap_rows(gap: pd.Series) -> list[tuple[str, list[str], float]]:
    """``(label, fields, gap)`` per bar: the fields drawn alone and the six mana deltas
    together, largest gap first, then every other field summed."""
    mana = [f for f in gap.index if f.startswith("mana_delta_")]
    rows = [(f, [f], gap[f]) for f in gap.index if f not in mana and drawn_alone(f, gap)]
    rows.append(("mana deltas, six fields", mana, gap[mana].sum()))
    shown = {f for _, fs, _ in rows for f in fs}
    rest = [f for f in gap.index if f not in shown]
    rows.sort(key=lambda r: -r[2])
    rows.append((f"the other {len(rest)} fields", rest, gap[rest].sum()))
    return rows


def bar_colour(label: str, fields: list[str], const: dict) -> tuple[str, str]:
    """A bar's colour by how gen-2's corpus changed its constant-predictor loss, and the
    note giving that change; the trailing fields are plain."""
    if label.startswith("the other"):
        return TRAILING, ""
    c1 = const[GEN1].reindex(fields).sum(min_count=1)
    c2 = const[FIRST].reindex(fields).sum(min_count=1)
    ratio = np.inf if c1 == 0 and c2 > 0 else c2 / c1 if c1 else 1.0
    colour = LARGER if ratio >= 1.25 else SMALLER if ratio <= 0.8 else SIMILAR
    return colour, f"{c1:.2f} → {c2:.2f}"


def draw_gap_bar(bax, y: float, row: tuple, const: dict) -> str:
    """One bar, its name, note and value; returns its colour."""
    label, fields, value = row
    colour, note = bar_colour(label, fields, const)
    bax.barh(y, value, height=0.66, color=colour, edgecolor="white", lw=0.8)
    name = FIELD_LABELS.get(label, label.replace("counters_delta_", "counters: ")
                            .replace("_", " "))
    bax.text(-0.103, y, name, ha="right", va="center", fontsize=8.2)
    bax.text(1.03, y, note, ha="left", va="center", fontsize=7.6, color=INK_SOFT,
             transform=bax.get_yaxis_transform())
    bax.text(value + (0.003 if value >= 0 else -0.003), y, f"{value:+.3f}",
             ha="left" if value >= 0 else "right", va="center", fontsize=7.2, color=INK)
    return colour


def draw_gap_bars(bax, rows: list, const: dict) -> float:
    """Panel (b)'s bars, top down; returns the share of the trailing fields' added loss
    that the fields with a larger constant-predictor loss carry."""
    added = {"larger": 0.0, "other": 0.0}
    for i, row in enumerate(rows):
        colour = draw_gap_bar(bax, len(rows) - 1 - i, row, const)
        if row[2] > 0:
            added["larger" if colour == LARGER else "other"] += row[2]
    return added["larger"] / (added["larger"] + added["other"])


def frame_gap_axes(bax, n_rows: int, total: float) -> None:
    """Panel (b)'s zero line, limits, labels, title and legend."""
    bax.axvline(0, color=INK, lw=0.9)
    bax.set_yticks([])
    bax.set_ylim(-0.6, n_rows - 0.4)
    bax.set_xlim(-0.1, 0.125)
    bax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
    bax.grid(axis="y", visible=False)
    bax.text(1.03, n_rows - 0.4, "constant-predictor\nloss, gen-1 → gen-2", fontsize=7.6,
             color=INK_SOFT, va="bottom", transform=bax.get_yaxis_transform())
    bax.set_xlabel(f"arm e64 (earlier inputs) minus gen-1, card-disjoint loss at epoch "
                   f"{GAP_EPOCH}\n(right: gen-2 trails; left: gen-2 leads)")
    bax.set_title(f"(b) The gap of {total:+.2f} at epoch {GAP_EPOCH}, field by field", pad=10,
                  x=-0.3)
    bax.legend(handles=[Patch(color=LARGER, label="gen-2's constant-predictor loss is a "
                              "quarter or more higher, or new"),
                        Patch(color=SIMILAR, label="within a fifth either way"),
                        Patch(color=SMALLER, label="a fifth or more lower, or gone"),
                        Patch(color=TRAILING, label="fields under 0.01 either way, summed")],
               loc="upper center", fontsize=7.8, bbox_to_anchor=(0.3, -0.13), ncol=2)


def gen1_vs_first_arm() -> None:
    """(a) the 47 field terms summed, by epoch; (b) each field's gap at epoch 18.

    Epoch 18 is the epoch of the gen-2 record's table; the gap swings from epoch to epoch
    as much as panel (a) shows, so (b) is one epoch's split, not a mean.
    """
    fe = csv("fields_by_epoch.csv")
    fig = plt.figure(figsize=(13.4, 7.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.62)
    ax, bax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    draw_shared_loss(ax, fe)
    at = fe[fe.epoch == GAP_EPOCH].pivot(index="field", columns="run",
                                         values="card_disjoint_loss")
    gap = (at[FIRST] - at[GEN1]).fillna(0)
    const = {run: constant_predictor_losses(fe[fe.run == run]) for run in (GEN1, FIRST)}
    rows = gap_rows(gap)
    share = draw_gap_bars(bax, rows, const)
    frame_gap_axes(bax, len(rows), gap.sum())
    fig.suptitle("Arms e64 (earlier inputs) and e64 sat above gen-1 on the 47 output-field "
                 "terms at every epoch from 4 on but one. At epoch 18,\nfields whose "
                 "constant-predictor loss "
                 f"gen-2's corpus made larger or new carry {share:.0%} of the loss the "
                 "trailing fields add", x=0.01, ha="left", y=1.01)
    save(fig, "gen1-vs-first-arm")
