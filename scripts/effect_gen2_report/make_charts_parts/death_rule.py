"""The death rule: every checkpoint's damage grid, the toughness sweep and the lethal
boundary by epoch."""

from __future__ import annotations

import matplotlib.pyplot as plt
from _lib.style import BLUE, GREEN, ORANGE, RED
from chart_style import WIDTH_COLOUR, save, shade
from lineage import LINES, NO_COPIES, WIDTHS
from matplotlib.lines import Line2D

from make_charts_parts.cells import colourbar, heatmap, rule_staircase
from make_charts_parts.checkpoints import is_merged, short, stage_of
from make_charts_parts.data import csv, grid_errors
from make_charts_parts.legend import stage_handles
from make_charts_parts.style import INK_SOFT, STAGE_LINE

#: The toughness-sweep grid's layout: one row per width, one column per stage.
STAGE_GRID = [[NO_COPIES.get(w), arm, f"{a} best", f"{a} last", f"{b} best", f"{b} last"]
              for w, (arm, a, b) in LINES.items()]


STAGE_COLUMNS = ["no copies", "arm with copies", "A run, kept epoch", "A run, last epoch",
                 "B run, kept epoch", "B run, last epoch"]


def stage_column_titles(axes, height: float) -> None:
    """Over the top row of a ``STAGE_GRID`` of panels, the name of each column."""
    for c, label in enumerate(STAGE_COLUMNS):
        axes[0][c].annotate(label, (0.5, height), xycoords="axes fraction", ha="center",
                            fontsize=9.5, fontweight="bold")


def damage_grids() -> None:
    """The damage grid of every checkpoint, laid out as the toughness sweep's grid."""
    all_grids = csv("damage_grids.csv")
    errors = grid_errors(all_grids)
    g = all_grids[all_grids.record_set == "probe set"]
    grids = {name: g[g.checkpoint == name].pivot(index="damage", columns="toughness",
                                                 values="predicted_death").values
             for name in set(g.checkpoint)}
    shown = [n for row in STAGE_GRID for n in row if n in grids and not
             (n.endswith(" last") and is_merged(n))]
    lowest = min(shown, key=errors.get)
    fig, axes = plt.subplots(3, 6, figsize=(15.2, 8.6), squeeze=False)
    for r, row in enumerate(STAGE_GRID):
        for c, name in enumerate(row):
            ax = axes[r][c]
            if name is None or name not in grids:
                ax.axis("off")
                continue
            if name.endswith(" last") and is_merged(name):
                ax.axis("off")
                ax.text(0.5, 0.5, "last epoch is\nthe kept epoch", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8.5, color=INK_SOFT, style="italic")
                continue
            heatmap(ax, grids[name])
            rule_staircase(ax)
            ax.set_title(f"{short(name)}\nerror {errors[name]:.3f}", fontsize=9,
                         fontweight="bold" if name == lowest else "normal",
                         loc="center")
            ax.tick_params(labelsize=7, length=0)
            if c == 0 or (r == 2 and c == 1):
                ax.set_ylabel(f"{WIDTHS[r]}-wide e\ndamage", color=WIDTH_COLOUR[WIDTHS[r]],
                              fontweight="bold")
            if r == 2 or name in ("e128",):
                ax.set_xlabel("toughness", fontsize=8.5)
    stage_column_titles(axes, 1.3)
    fig.subplots_adjust(hspace=0.5, wspace=0.12)
    colourbar(fig, axes, shrink=0.5, pad=0.015)
    fig.suptitle("Predicted death of a damage spell's target, 20 probe records per cell. The rule "
                 "kills in every cell below the black staircase, the diagonal included "
                 "(damage ≥ toughness).\nError: mean absolute difference from the rule's 0 or 1 "
                 f"over the 64 cells; the lowest, {short(lowest)}'s, in bold",
                 x=0.01, ha="left", y=1.02, fontsize=10.5)
    save(fig, "damage-grids")


def toughness_sweep_records() -> None:
    """One band per damage group: lowest to highest record at each toughness, median line.

    Activated pings, a permanent's paid ability dealing 1 damage (Prodigal Sorcerer's
    {T}), form their own group, apart from 1-damage spells and triggers. Both 1-damage
    groups stop dying at the same toughness, so their dotted rule lines share one place
    and are drawn as one line of alternating dashes.
    """
    sr = csv("sweep_records.csv")
    meta = csv("toughness_sweep_records.csv").set_index("record")
    meta["group"] = [("1 activated" if k == "activated" and d == 1 else str(d))
                     for d, k in zip(meta.damage, meta.kind)]
    groups = [("1", 1, BLUE, "1, spell or trigger", (0, (4, 4))),
              ("1 activated", 1, "#8e5bb5", "1, activated ping", (4, (4, 4))),
              ("2", 2, GREEN, "2", ":"), ("3", 3, ORANGE, "3", ":"), ("5", 5, RED, "5", ":")]
    available = set(sr.checkpoint)
    fig, axes = plt.subplots(len(STAGE_GRID), len(STAGE_COLUMNS),
                             figsize=(2.9 * len(STAGE_COLUMNS), 2.8 * len(STAGE_GRID)),
                             sharey=True, squeeze=False)
    empty = []
    for r, row in enumerate(STAGE_GRID):
        for c, name in enumerate(row):
            ax = axes[r][c]
            if name not in available:
                ax.axis("off")
                empty.append(ax)
                continue
            d = sr[(sr.checkpoint == name) & (sr.sweep == "toughness")]
            d = d.join(meta[["group"]], on="record")
            ax.axhline(0.5, color="black", lw=0.8)
            for group, damage, colour, label, dashes in groups:
                g = d[d.group == group].groupby("value").prediction
                n = d[d.group == group].record.nunique()
                ax.fill_between(g.min().index, g.min(), g.max(), color=colour, alpha=0.16, lw=0)
                ax.plot(g.median().index, g.median(), color=colour, lw=1.6,
                        label=f"{label} ({n})")
                ax.axvline(damage + 0.5, color=colour, lw=1.0, ls=dashes)
            ax.set_title(name, fontsize=9.5, loc="center", fontweight="normal")
            ax.set_xticks(range(1, 9))
            ax.tick_params(labelsize=8)
            ax.set_ylim(0, 1)
            if r == len(STAGE_GRID) - 1 or STAGE_GRID[r + 1][c] not in available:
                ax.set_xlabel("target's toughness", fontsize=8.5)
        first = next((c for c, name in enumerate(row) if name in available), None)
        if first is not None:
            axes[r][first].set_ylabel(f"e width {WIDTHS[r]}\npredicted death", fontsize=9)
            axes[r][first].yaxis.set_tick_params(labelleft=True)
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


def boundary_by_epoch() -> None:
    """Rows per width; the arm and A run on the left, the B run on the right.

    The metric is the predicted death given that the hit creature is affected, the
    death head alone, on 40 qualifying training records read at every epoch.
    """
    b = csv("boundary_by_epoch.csv")
    ck = csv("checkpoints.csv")
    widths = [w for w in WIDTHS if LINES[w][1] in set(b.run)]
    fig, axes = plt.subplots(len(widths), 2, figsize=(12, 2.75 * len(widths)), sharey=True,
                             squeeze=False)
    a_range = b[b.run.str.startswith(("A", "e"))].epoch
    b_range = b[b.run.str.startswith("B")].epoch
    for r, width in enumerate(widths):
        arm, a, bb = LINES[width]
        for ax, runs in ((axes[r][0], (arm, a)), (axes[r][1], (bb,))):
            ax.axhspan(0.5, 1, color="#f2f2f2", lw=0, zorder=0)
            ax.axhline(0.5, color="black", lw=0.9, zorder=1)
            for metric, colour, label, marker in BOUNDARY_SERIES:
                for run in runs:
                    d = b[b.run == run].sort_values("epoch")
                    if d.empty:
                        continue
                    ax.plot(d.epoch, d[metric], marker=marker, ms=3.5, color=colour,
                            ls=STAGE_LINE[stage_of(run)], lw=1.6 if run != arm else 1.2,
                            label=label if run == runs[-1] else None)
            for _, k in ck[ck.run.isin(runs) & (ck.role == "best")].iterrows():
                ax.axvline(k.epoch, color=WIDTH_COLOUR[width], lw=1.0, ls="--", zorder=1)
            ax.set_ylim(0, 1)
        kept_a = ck[(ck.run == a) & (ck.role == "best")].epoch
        left, right = axes[r][0], axes[r][1]
        left.set_xlim(a_range.min() - 1, a_range.max() + 1)
        right.set_xlim(b_range.min() - 1, b_range.max() + 1)
        arm_epochs = b[b.run == arm].epoch
        if not arm_epochs.empty:
            left.axvspan(left.get_xlim()[0], arm_epochs.max() + 0.5, color=shade(
                WIDTH_COLOUR[width], 0.12), lw=0, zorder=0)
            left.text(arm_epochs.min(), 0.04, f"arm {arm}", fontsize=7.5, color=INK_SOFT)
        else:
            left.text(left.get_xlim()[0] + 1, 0.04, f"arm {arm}: epochs not read",
                      fontsize=7.5, color=INK_SOFT)
        left.set_title(f"{width}-wide e: arm, then run {a} at the full rate",
                       color=WIDTH_COLOUR[width], fontsize=10)
        origin = f", from {a}'s epoch {int(kept_a.iloc[0])}" if not kept_a.empty else ""
        right.set_title(f"run {bb} at a tenth of the rate{origin}", color=WIDTH_COLOUR[width],
                        fontsize=10)
        left.set_ylabel("predicted death\ngiven affected")
        if r == len(widths) - 1:
            left.set_xlabel("epoch")
            right.set_xlabel("epoch")
    handles = [Line2D([], [], color=c, marker=m, ms=4, lw=1.6, label=lab)
               for _, c, lab, m in BOUNDARY_SERIES]
    handles += stage_handles(lambda s: dict(color=INK_SOFT, ls=STAGE_LINE[s], lw=1.4))
    handles.append(Line2D([], [], color=INK_SOFT, ls="--", lw=1.0,
                          label="vertical: the run's lowest card-disjoint epoch"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06),
               fontsize=8.5)
    fig.suptitle("Where the lethal boundary sits, epoch by epoch, on 40 training records: a sharp "
                 "boundary at the rule puts\n“lethal by 1” near 1 and “short by 1” near 0, on "
                 "either side of the even-chance line (shaded above it)", x=0.01, ha="left",
                 y=0.99)
    fig.subplots_adjust(hspace=0.42, wspace=0.06)
    save(fig, "boundary-by-epoch")
