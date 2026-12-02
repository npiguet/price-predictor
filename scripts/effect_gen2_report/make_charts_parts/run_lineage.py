"""The run lineage: every run as a bar over its epochs, with its probed checkpoints.

Its figures are drawn for the gen-2 record and the knowledge-probes record; their titles
state each record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass

import lineage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import WIDTH_COLOUR, save, shade
from lineage import RUN_LIST
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from make_charts_parts.checkpoints import UNKEPT_BEST, checkpoint_marker, gen2, run_colour, short
from make_charts_parts.data import csv, number_word
from make_charts_parts.strips import grouped_positions, width_groups
from make_charts_parts.style import INK, INK_SOFT, NO_COPIES_GRAY, darker

#: What each run is, beneath its name on the lineage chart.
RUN_NOTES = {"e64 (earlier inputs)": "first arm, before the input corrections",
             "e64": "first arm again, corrected inputs",
             "e128": "e64 at width 128",
             "e64-lethality": "e64 with lethality copies",
             "e128-lethality": "e128 with lethality copies",
             "e256-lethality": "e128-lethality at width 256"}


def run_note(run) -> str:
    if run.name in RUN_NOTES:
        return RUN_NOTES[run.name]
    if lineage.stage(run) == "A":
        return "resumes the arm, full learning rate"
    return f"{run.parent}'s kept epoch at a tenth of the rate"


def lineage_marker(name: str, role: str, width: int | None) -> dict:
    """``plot`` keywords for a probed checkpoint on a run's bar: its usual marker, darker."""
    base = NO_COPIES_GRAY if width is None else WIDTH_COLOUR[width]
    style = checkpoint_marker(name, 8.5)
    style.update(color=darker(base, 0.25), mec=darker(base, 0.25), mew=1.6)
    if role == "last":
        style["mfc"] = "white"
    else:
        style.pop("mfc", None)
    return style


@dataclass(frozen=True)
class LineageRows:
    """The runs and probed checkpoints of the lineage, each run's row y and the bars'
    height. The y axis runs downward."""

    runs: pd.DataFrame
    ck: pd.DataFrame
    ys: dict[str, float]
    height: float = 0.36


def draw_run_bars(ax, lin: LineageRows, rows: list) -> None:
    """A bar over each run's epochs, named at its left, an arrow from the epoch it resumes."""
    ys, height = lin.ys, lin.height
    for width, run, note in rows:
        r, yy = lin.runs.loc[run], ys[run]
        first, last = int(r.first_epoch), int(r.last_epoch)
        if run == "e64 (earlier inputs)":
            face, edge, hatch = "white", NO_COPIES_GRAY, "////"
        elif r.lethality_copies == 0:
            face, edge, hatch = shade(NO_COPIES_GRAY, 0.5), NO_COPIES_GRAY, None
        else:
            face, edge, hatch = run_colour(run), WIDTH_COLOUR[width], None
        ax.add_patch(Rectangle((first - 0.5, yy - height / 2), last - first + 1, height,
                               facecolor=face, edgecolor=edge, hatch=hatch, lw=0.8, zorder=2))
        ax.text(-1.0, yy - 0.08, short(run), ha="right", va="bottom", fontsize=9.2,
                fontweight="bold", color=INK)
        ax.text(-1.0, yy - 0.04, note, ha="right", va="top", fontsize=7.4, color=INK_SOFT)
        parent = r.continues if isinstance(r.continues, str) and r.continues else None
        if parent in ys:
            start = first - 1  # the epoch whose weights the run starts from
            ax.annotate("", (first - 0.5, yy), (start, ys[parent] + height / 2),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0,
                                        shrinkB=0, mutation_scale=10,
                                        connectionstyle="arc3,rad=0.3"), zorder=4)


def draw_probed_checkpoints(ax, lin: LineageRows) -> None:
    """The probed checkpoints on their runs' bars, labelled with the names every other chart
    uses; an arm's checkpoint is its row's name, so it is labelled by its epoch alone."""
    runs, ck, ys, height = lin.runs, lin.ck, lin.ys, lin.height
    names = {UNKEPT_BEST: f"{UNKEPT_BEST}, not kept"}
    for _, c in ck.iterrows():
        yy = ys.get(c.run)
        if c.checkpoint == "A256 last" or yy is None:
            continue
        width = None if runs.loc[c.run].lethality_copies == 0 else int(c.e_width)
        ax.plot(c.epoch, yy, zorder=5, **lineage_marker(c.checkpoint, c.role, width))
        label = (f"epoch {c.epoch}" if c.checkpoint == c.run
                 else names.get(c.checkpoint, short(c.checkpoint)))
        below = c.checkpoint == UNKEPT_BEST  # clear of the kept epoch's label beside it
        # The y axis runs downward: yy − height / 2 is the bar's top edge.
        ax.annotate(label, (c.epoch, yy + (height if below else -height) / 2),
                    xytext=(3, -2 if below else 2), textcoords="offset points", ha="left",
                    va="top" if below else "bottom", fontsize=7.8, color=INK, zorder=6)
    if "B256" in ys and "A256 best" in set(ck.checkpoint):
        kept = int(ck[ck.checkpoint == "A256 best"].epoch.iloc[0])
        ax.plot(kept, ys["B256"], zorder=5, **lineage_marker("B256 kept", "best", 256))
        ax.annotate(f"kept: A256's epoch {kept}", (kept, ys["B256"]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=7.8,
                    color=INK)


def run_lineage() -> None:
    """Every gen-2 run as a bar over its epochs, with the checkpoints probed on it.

    An A run resumes its arm after the arm's last epoch; a B run starts from its A run's
    kept epoch at a tenth of the learning rate. Run B256 never went below the checkpoint it
    started from, so it keeps run A256's epoch 53, and ``B256 best`` is its own lowest
    epoch, 55, probed but not kept.
    """
    runs = csv("runs.csv").set_index("run")
    ck = csv("checkpoints.csv")
    rows = [(r.width, r.name, run_note(r)) for r in sorted(RUN_LIST, key=lambda r: r.width)
            if r.name in runs.index]
    positions = grouped_positions([width for width, _, _ in rows], 0.6)
    ys = {run: yy for (_, run, _), yy in zip(rows, positions)}
    y = positions[-1] + 1
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    lin = LineageRows(runs, ck, ys)
    draw_run_bars(ax, lin, rows)
    draw_probed_checkpoints(ax, lin)
    for width, members in width_groups([w for w, _, _ in rows], positions):
        ax.text(-23.5, np.mean(members), f"e width {width}", rotation=90, ha="center",
                va="center", fontsize=9.5, fontweight="bold", color=WIDTH_COLOUR[width])
        ax.plot([-22.3, -22.3], [min(members) - 0.3, max(members) + 0.3],
                color=WIDTH_COLOUR[width], lw=2, clip_on=False)
    ax.set_yticks([])
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_xlim(0, 75)
    ax.set_xticks(range(0, 75, 10))
    ax.set_xlabel("epoch")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor="white", edgecolor=NO_COPIES_GRAY, hatch="////",
                     label="earlier inputs"),
               Patch(facecolor=shade(NO_COPIES_GRAY, 0.5), edgecolor=NO_COPIES_GRAY,
                     label="no lethality copies"),
               Line2D([], [], label="arm", **lineage_marker("e64-lethality", "best", None)),
               Line2D([], [], label="A run", **lineage_marker("A64 best", "best", None)),
               Line2D([], [], label="B run", **lineage_marker("B64 best", "best", None)),
               Line2D([], [], label="kept epoch: filled; last epoch: hollow",
                      **lineage_marker("B64 last", "last", None)),
               Line2D([], [], color=INK, lw=1, label="starts from")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.36, -0.09), ncol=7,
              fontsize=8, handlelength=1.5, columnspacing=1.1)
    ax.text(-24.5, -1.25, f"The {number_word(len(gen2(ck.checkpoint)))} probed checkpoints and "
            "the runs they come from; an arrow marks the weights a continuation starts from",
            ha="left", va="bottom",
            fontsize=11, color=INK, clip_on=False)
    save(fig, "run-lineage")
