"""Activated pings: the affected gate under edits and the predicted death at toughness 1.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import WIDTH_OF
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import (
    NO_COPY_RUNS,
    checkpoint_marker,
    gen2,
    run_colour,
    run_of,
    short,
    stage_of,
)
from make_charts_parts.data import csv, ping_predictions
from make_charts_parts.strips import band, grouped_positions
from make_charts_parts.style import INK, INK_SOFT

#: Each edit's label on the chart, keyed by its name in ``ping_gate_edits.csv``.
EDIT_LABELS = {
    "as collected": "as collected",
    "moved to the first main phase": "moved to the first main phase",
    "source untapped": "source untapped",
    "read as a spell: AB$ to SP$, cost dropped":
        "read as a spell: AB\\$ → SP\\$, cost dropped",
    "'any target' read as 'target creature'": "\"any target\" read as \"target creature\"",
    "a healer's 'prevent the next 1 damage' text in its place":
        "control: a healer's \"prevent the next\n1 damage\" text in its place",
}
#: The record as collected, the value every edit is drawn from.
BASE_EDIT = "as collected"
#: The one rewording the chart's title singles out, shaded.
WORDING_EDIT = "'any target' read as 'target creature'"


def is_control(edit: str) -> bool:
    """Whether the edit is the healer control, whose rule is the opposite answer."""
    return "prevent" in edit


@dataclass
class EditRows:
    """The affected gate per edit and checkpoint, each edit's row y, and each checkpoint's
    offset within a row."""

    p: pd.DataFrame

    def __post_init__(self) -> None:
        edits = list(self.p.index)
        # The healer control sits below a gap: its rule is the opposite answer.
        self.ys = {edit: len(edits) - 1 - i + (-0.35 if is_control(edit) else 0.0)
                   for i, edit in enumerate(edits)}
        self.offsets = np.linspace(0.2, -0.2, len(self.p.columns))


def draw_edit_checkpoint(ax, rows: EditRows, k: int, name: str) -> None:
    """One checkpoint's gate under every edit, each edit a dumbbell from the record as
    collected, applied alone."""
    p, off = rows.p, rows.offsets[k]
    style = checkpoint_marker(name, 7)
    others = [e for e in p.index if e != BASE_EDIT] if BASE_EDIT in p.index else []
    for edit in others:
        y = rows.ys[edit] + off
        ax.plot([p.loc[BASE_EDIT, name], p.loc[edit, name]], [y, y], color=style["mec"],
                lw=1.1, alpha=0.5, zorder=2)
        ax.plot(p.loc[BASE_EDIT, name], y, "|", color=GRAY, ms=7, mew=1.3, zorder=2)
    ax.plot([p.loc[e, name] for e in p.index], [rows.ys[e] + off for e in p.index], zorder=3,
            label=short(name), **style)


def edit_legend(ax) -> None:
    """The checkpoints, the as-collected tick and the rule's tick, below the chart."""
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="|", color=GRAY, ls="none", ms=8, mew=1.3))
    names.append("as collected, before the edit")
    handles.append(Line2D([], [], marker="|", color=INK, ls="none", ms=12, mew=2))
    names.append("the rule")
    ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3,
              fontsize=8.3)


def frame_edit_rows(ax, rows: EditRows) -> None:
    """The wording edit shaded, and a rule between the edits and the control."""
    edits = list(rows.p.index)
    if WORDING_EDIT in rows.ys:
        band(ax, rows.ys[WORDING_EDIT], "#efe9f7")
    hits = [e for e in edits if not is_control(e)]  # the edits that keep a damage ping
    if len(hits) < len(edits):
        ax.axhline(min(rows.ys[e] for e in hits) - 0.67, color=GRAY, lw=0.6)


def ping_gate_edits() -> None:
    """The affected gate at the targeted creature of five activated damage records, under six
    edits, each applied alone to the record as collected."""
    rows = EditRows(csv("ping_gate_edits.csv").set_index("edit"))
    edits = list(rows.p.index)
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    frame_edit_rows(ax, rows)
    for k, name in enumerate(rows.p.columns):
        draw_edit_checkpoint(ax, rows, k, name)
    ax.axvline(0.5, color=INK, lw=0.8, zorder=1)
    for edit in edits:
        ax.plot(0.0 if is_control(edit) else 1.0, rows.ys[edit], "|", color=INK, ms=15, mew=2.2,
                zorder=4)
    ax.set_yticks([rows.ys[e] for e in edits], [EDIT_LABELS.get(e, e) for e in edits])
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(min(rows.ys.values()) - 0.6, len(edits) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean predicted chance the targeted creature is affected (the affected gate), "
                  "five activated damage records; black tick = the rule")
    edit_legend(ax)
    ax.set_title("Only rewording \"any target\" as \"target creature\" puts the affected gate "
                 "above 0.9 on every checkpoint read", loc="left", fontsize=10.5)
    save(fig, "ping-gate-edits")


def ping_deaths() -> None:
    """Predicted death of a toughness-1 creature under each of the four activated 1-damage
    pings of the toughness sweep, per checkpoint, the median marked."""
    values = ping_predictions()
    order = [n for n in NO_COPY_RUNS if n in values.index]
    order += sorted(gen2(values.index, copies_only=True), key=lambda n: WIDTH_OF[run_of(n)])
    widths = [None if stage_of(n) == "none" else WIDTH_OF[run_of(n)] for n in order]
    ys = grouped_positions(widths, 0.6)
    fig, ax = plt.subplots(figsize=(8.6, 0.33 * len(order) + 1.8))
    ax.axvspan(0, 0.5, color="#ececec", lw=0, zorder=0)
    ax.text(0.25, 0.012, "wrong side of an even chance:\npredicted to survive", ha="center",
            va="bottom", fontsize=7.6, color=INK_SOFT, transform=ax.transAxes)
    for name, y in zip(order, ys):
        ax.plot(values.loc[name], np.full(values.shape[1], y), "|", ms=8, mew=1.4,
                color=run_colour(name), zorder=3)
        ax.plot(values.loc[name].median(), y, zorder=4, **checkpoint_marker(name, 7.5))
        ax.text(1.02, y, f"{values.loc[name].median():.2f}", va="center", fontsize=7.8,
                color=INK_SOFT, transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=INK, lw=0.9)
    ax.set_yticks(ys, [short(n) for n in order], fontsize=8.3)
    for label, width in zip(ax.get_yticklabels(), widths):
        if width is not None:
            label.set_color(WIDTH_COLOUR[width])
    ax.set_ylim(ys[-1] + 0.6, -1.0)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.text(1.02, 1.0, "median", fontsize=7.8, color=INK_SOFT, va="bottom",
            transform=ax.transAxes)
    ax.set_xlabel("predicted death of the toughness-1 target: marker = median of the four "
                  "pings, ticks = each ping")
    ax.set_title("Activated 1-damage pings at a toughness-1 creature: every 64-wide checkpoint "
                 "but\ne64 (earlier inputs), and arm e256-lethality, predict on the median ping "
                 "that it\nsurvives; every 128-wide checkpoint and run A256, that it dies",
                 fontsize=10.5, pad=16)
    save(fig, "ping-deaths")
