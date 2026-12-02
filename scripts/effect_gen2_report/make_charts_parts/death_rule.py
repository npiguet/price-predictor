"""The death rule: every checkpoint's damage grid, the toughness sweep and the lethal
boundary by epoch.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import matplotlib.pyplot as plt
import pandas as pd
from _lib.style import BLUE, GREEN, ORANGE, RED
from chart_style import WIDTH_COLOUR, save, shade
from lineage import LINES, NO_COPIES, WIDTHS
from matplotlib.lines import Line2D

from make_charts_parts.cells import colourbar, heatmap, rule_staircase
from make_charts_parts.checkpoints import is_merged_last, short, stage_of
from make_charts_parts.data import csv, grid_errors
from make_charts_parts.legend import stage_handles
from make_charts_parts.style import INK_SOFT, STAGE_LINE

#: The toughness-sweep grid's layout: one row per width, one column per stage.
STAGE_GRID = [[NO_COPIES.get(w), arm, f"{a} best", f"{a} last", f"{b} best", f"{b} last"]
              for w, (arm, a, b) in LINES.items()]
STAGE_COLUMNS = ["no copies", "arm with copies", "A run, kept epoch", "A run, last epoch",
                 "B run, kept epoch", "B run, last epoch"]


class Slot(NamedTuple):
    """One panel of the ``STAGE_GRID``: its row, column and checkpoint (None if empty)."""

    row: int
    col: int
    name: str | None


def stage_slots() -> list[Slot]:
    """Every panel of the ``STAGE_GRID``, row by row."""
    return [Slot(r, c, name) for r, row in enumerate(STAGE_GRID) for c, name in enumerate(row)]


def stage_column_titles(axes, height: float) -> None:
    """Over the top row of a ``STAGE_GRID`` of panels, the name of each column."""
    for c, label in enumerate(STAGE_COLUMNS):
        axes[0][c].annotate(label, (0.5, height), xycoords="axes fraction", ha="center",
                            fontsize=9.5, fontweight="bold")


@dataclass
class DamageGrids:
    """Each checkpoint's probe-set damage grid, its error against the rule, and the
    checkpoint with the lowest error among those drawn."""

    grids: dict
    errors: pd.Series
    lowest: str = ""

    @classmethod
    def read(cls) -> DamageGrids:
        all_grids = csv("damage_grids.csv")
        g = all_grids[all_grids.record_set == "probe set"]
        grids = {name: g[g.checkpoint == name].pivot(index="damage", columns="toughness",
                                                     values="predicted_death").values
                 for name in set(g.checkpoint)}
        out = cls(grids, grid_errors(all_grids))
        shown = [n for row in STAGE_GRID for n in row if n in grids and not is_merged_last(n)]
        out.lowest = min(shown, key=out.errors.get)
        return out


def opens_row(slot: Slot) -> bool:
    """Whether the panel is the first drawn in its row: column 0, or column 1 of the
    256-wide row, which has no arm without copies."""
    return slot.col == 0 or (slot.row == 2 and slot.col == 1)


def draw_damage_panel(ax, slot: Slot, dg: DamageGrids) -> None:
    """One checkpoint's grid, titled with its error; a merged run's last epoch says so."""
    name = slot.name
    if name is None or name not in dg.grids:
        ax.axis("off")
        return
    if is_merged_last(name):
        ax.axis("off")
        ax.text(0.5, 0.5, "last epoch is\nthe kept epoch", transform=ax.transAxes,
                ha="center", va="center", fontsize=8.5, color=INK_SOFT, style="italic")
        return
    heatmap(ax, dg.grids[name])
    rule_staircase(ax)
    ax.set_title(f"{short(name)}\nerror {dg.errors[name]:.3f}", fontsize=9,
                 fontweight="bold" if name == dg.lowest else "normal", loc="center")
    ax.tick_params(labelsize=7, length=0)
    if opens_row(slot):
        width = WIDTHS[slot.row]
        ax.set_ylabel(f"{width}-wide e\ndamage", color=WIDTH_COLOUR[width], fontweight="bold")
    if slot.row == 2 or name in ("e128",):
        ax.set_xlabel("toughness", fontsize=8.5)


def damage_grids() -> None:
    """The damage grid of every checkpoint, laid out as the toughness sweep's grid."""
    dg = DamageGrids.read()
    fig, axes = plt.subplots(3, 6, figsize=(15.2, 8.6), squeeze=False)
    for slot in stage_slots():
        draw_damage_panel(axes[slot.row][slot.col], slot, dg)
    stage_column_titles(axes, 1.3)
    fig.subplots_adjust(hspace=0.5, wspace=0.12)
    colourbar(fig, axes, shrink=0.5, pad=0.015)
    fig.suptitle("Predicted death of a damage spell's target, 20 probe records per cell. The rule "
                 "kills in every cell below the black staircase, the diagonal included "
                 "(damage ≥ toughness).\nError: mean absolute difference from the rule's 0 or 1 "
                 f"over the 64 cells; the lowest, {short(dg.lowest)}'s, in bold",
                 x=0.01, ha="left", y=1.02, fontsize=10.5)
    save(fig, "damage-grids")


#: The toughness sweep's damage groups: group, damage, colour, label and the dashes of its
#: rule line. The two 1-damage groups share one place, so their dashes alternate.
TOUGHNESS_GROUPS = [("1", 1, BLUE, "1, spell or trigger", (0, (4, 4))),
                    ("1 activated", 1, "#8e5bb5", "1, activated ping", (4, (4, 4))),
                    ("2", 2, GREEN, "2", ":"), ("3", 3, ORANGE, "3", ":"),
                    ("5", 5, RED, "5", ":")]


def toughness_sweep() -> pd.DataFrame:
    """The toughness sweep's predictions, each record with its damage group."""
    sr = csv("sweep_records.csv")
    meta = csv("toughness_sweep_records.csv").set_index("record")
    meta["group"] = [("1 activated" if k == "activated" and d == 1 else str(d))
                     for d, k in zip(meta.damage, meta.kind)]
    return sr[sr.sweep == "toughness"].join(meta[["group"]], on="record")


def draw_toughness_panel(ax, d: pd.DataFrame, name: str) -> None:
    """One checkpoint's band and median line per damage group, each group's rule line."""
    ax.axhline(0.5, color="black", lw=0.8)
    for group, damage, colour, label, dashes in TOUGHNESS_GROUPS:
        g = d[d.group == group].groupby("value").prediction
        n = d[d.group == group].record.nunique()
        ax.fill_between(g.min().index, g.min(), g.max(), color=colour, alpha=0.16, lw=0)
        ax.plot(g.median().index, g.median(), color=colour, lw=1.6, label=f"{label} ({n})")
        ax.axvline(damage + 0.5, color=colour, lw=1.0, ls=dashes)
    ax.set_title(name, fontsize=9.5, loc="center", fontweight="normal")
    ax.set_xticks(range(1, 9))
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, 1)


def ends_column(slot: Slot, available: set) -> bool:
    """Whether no panel is drawn below this one."""
    return slot.row == len(STAGE_GRID) - 1 or STAGE_GRID[slot.row + 1][slot.col] not in available


def label_row_starts(axes, available: set) -> None:
    """On each row's first drawn panel, the width and the y axis's labels."""
    for r, row in enumerate(STAGE_GRID):
        first = next((c for c, name in enumerate(row) if name in available), None)
        if first is not None:
            axes[r][first].set_ylabel(f"e width {WIDTHS[r]}\npredicted death", fontsize=9)
            axes[r][first].yaxis.set_tick_params(labelleft=True)


def toughness_sweep_records() -> None:
    """One band per damage group: lowest to highest record at each toughness, median line.

    Activated pings, a permanent's paid ability dealing 1 damage (Prodigal Sorcerer's
    {T}), form their own group, apart from 1-damage spells and triggers. Both 1-damage
    groups stop dying at the same toughness, so their dotted rule lines share one place
    and are drawn as one line of alternating dashes.
    """
    tough = toughness_sweep()
    available = set(csv("sweep_records.csv").checkpoint)
    fig, axes = plt.subplots(len(STAGE_GRID), len(STAGE_COLUMNS),
                             figsize=(2.9 * len(STAGE_COLUMNS), 2.8 * len(STAGE_GRID)),
                             sharey=True, squeeze=False)
    empty = []
    for slot in stage_slots():
        ax = axes[slot.row][slot.col]
        if slot.name not in available:
            ax.axis("off")
            empty.append(ax)
            continue
        draw_toughness_panel(ax, tough[tough.checkpoint == slot.name], slot.name)
        if ends_column(slot, available):
            ax.set_xlabel("target's toughness", fontsize=8.5)
    label_row_starts(axes, available)
    stage_column_titles(axes, 1.22)
    handles, labels = axes[0][0].get_legend_handles_labels()
    # The empty bottom-left slot holds the legend, kept clear of the next panel's axis label.
    (empty[-1] if empty else axes[0][-1]).legend(
        handles, labels, fontsize=8, loc="center left", bbox_to_anchor=(-0.12, 0.5),
        title="damage, ability (records)", title_fontsize=8, alignment="left")
    fig.subplots_adjust(hspace=0.45, wspace=0.12)
    fig.suptitle("Toughness sweep: band from lowest to highest record at each toughness, line at"
                 " the median; the rule says each group stops dying at its dotted line", y=0.99,
                 fontweight="normal")
    save(fig, "toughness-sweep-records")


#: The three distances from the lethal boundary, dark for the hit that should kill.
BOUNDARY_SERIES = (("lethal_by_1", "#2e1a5e", "lethal by 1 point", "v"),
                   ("exactly_lethal", "#7d5bb0", "exactly lethal", "o"),
                   ("short_by_1", "#b9a2d8", "short by 1 point", "^"))


@dataclass(frozen=True)
class Boundary:
    """The boundary metrics per run and epoch, and the probed checkpoints."""

    b: pd.DataFrame
    ck: pd.DataFrame


def draw_boundary_runs(ax, b: pd.DataFrame, runs: tuple, arm: str) -> None:
    """Each distance's curve per run, in the run's stage line; the last run's named."""
    for metric, colour, label, marker in BOUNDARY_SERIES:
        for run in runs:
            d = b[b.run == run].sort_values("epoch")
            if not d.empty:
                ax.plot(d.epoch, d[metric], marker=marker, ms=3.5, color=colour,
                        ls=STAGE_LINE[stage_of(run)], lw=1.6 if run != arm else 1.2,
                        label=label if run == runs[-1] else None)


def boundary_panel(ax, data: Boundary, runs: tuple, width: int) -> None:
    """One panel of ``runs``: the even-chance line, shaded above, the curves and each run's
    lowest card-disjoint epoch."""
    ax.axhspan(0.5, 1, color="#f2f2f2", lw=0, zorder=0)
    ax.axhline(0.5, color="black", lw=0.9, zorder=1)
    draw_boundary_runs(ax, data.b, runs, LINES[width][0])
    for _, k in data.ck[data.ck.run.isin(runs) & (data.ck.role == "best")].iterrows():
        ax.axvline(k.epoch, color=WIDTH_COLOUR[width], lw=1.0, ls="--", zorder=1)
    ax.set_ylim(0, 1)


def shade_arm_epochs(left, b: pd.DataFrame, width: int) -> None:
    """The arm's epochs shaded in the width's hue and named, or a note that none were read."""
    arm = LINES[width][0]
    arm_epochs = b[b.run == arm].epoch
    if not arm_epochs.empty:
        left.axvspan(left.get_xlim()[0], arm_epochs.max() + 0.5, color=shade(
            WIDTH_COLOUR[width], 0.12), lw=0, zorder=0)
        left.text(arm_epochs.min(), 0.04, f"arm {arm}", fontsize=7.5, color=INK_SOFT)
    else:
        left.text(left.get_xlim()[0] + 1, 0.04, f"arm {arm}: epochs not read",
                  fontsize=7.5, color=INK_SOFT)


def title_boundary_row(left, right, data: Boundary, width: int) -> None:
    """Each panel's title: the runs it shows, B's naming the epoch it starts from."""
    _, a, bb = LINES[width]
    kept_a = data.ck[(data.ck.run == a) & (data.ck.role == "best")].epoch
    left.set_title(f"{width}-wide e: arm, then run {a} at the full rate",
                   color=WIDTH_COLOUR[width], fontsize=10)
    origin = f", from {a}'s epoch {int(kept_a.iloc[0])}" if not kept_a.empty else ""
    right.set_title(f"run {bb} at a tenth of the rate{origin}", color=WIDTH_COLOUR[width],
                    fontsize=10)
    left.set_ylabel("predicted death\ngiven affected")


def boundary_row(row_axes, data: Boundary, width: int) -> None:
    """One width's row: the arm and A run on the left, the B run on the right."""
    arm, a, bb = LINES[width]
    left, right = row_axes
    boundary_panel(left, data, (arm, a), width)
    boundary_panel(right, data, (bb,), width)
    b = data.b
    left.set_xlim(b[b.run.str.startswith(("A", "e"))].epoch.min() - 1,
                  b[b.run.str.startswith(("A", "e"))].epoch.max() + 1)
    right.set_xlim(b[b.run.str.startswith("B")].epoch.min() - 1,
                   b[b.run.str.startswith("B")].epoch.max() + 1)
    shade_arm_epochs(left, b, width)
    title_boundary_row(left, right, data, width)


def boundary_legend(fig) -> None:
    """The three distances, the stages' line styles and the lowest-epoch line."""
    handles = [Line2D([], [], color=c, marker=m, ms=4, lw=1.6, label=lab)
               for _, c, lab, m in BOUNDARY_SERIES]
    handles += stage_handles(lambda s: dict(color=INK_SOFT, ls=STAGE_LINE[s], lw=1.4))
    handles.append(Line2D([], [], color=INK_SOFT, ls="--", lw=1.0,
                          label="vertical: the run's lowest card-disjoint epoch"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06),
               fontsize=8.5)


def boundary_by_epoch() -> None:
    """Rows per width; the arm and A run on the left, the B run on the right.

    The metric is the predicted death given that the hit creature is affected, the
    death head alone, on 40 qualifying training records read at every epoch.
    """
    data = Boundary(csv("boundary_by_epoch.csv"), csv("checkpoints.csv"))
    widths = [w for w in WIDTHS if LINES[w][1] in set(data.b.run)]
    fig, axes = plt.subplots(len(widths), 2, figsize=(12, 2.75 * len(widths)), sharey=True,
                             squeeze=False)
    for r, width in enumerate(widths):
        boundary_row(axes[r], data, width)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    boundary_legend(fig)
    fig.suptitle("Where the lethal boundary sits, epoch by epoch, on 40 training records: a sharp "
                 "boundary at the rule puts\n“lethal by 1” near 1 and “short by 1” near 0, on "
                 "either side of the even-chance line (shaded above it)", x=0.01, ha="left",
                 y=0.99)
    fig.subplots_adjust(hspace=0.42, wspace=0.06)
    save(fig, "boundary-by-epoch")
