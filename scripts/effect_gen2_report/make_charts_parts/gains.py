"""e against a random vector of its width, per target and checkpoint.

Its figures are drawn for the knowledge-probes record; their titles state that record's
findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import WIDTHS

from make_charts_parts.cells import HeaderStyle, HeatCell, HeatRowStyle, column_headers, heat_row
from make_charts_parts.checkpoints import gen2, gen2_checkpoints
from make_charts_parts.data import csv
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.strips import StripRow, band, grouped_positions, strip, width_groups
from make_charts_parts.style import GAIN_CMAP, INK, INK_SOFT

#: Families in the probes record's order, with a label per target.
GAIN_FAMILIES = [
    ("magnitudes", "Magnitudes", [
        ("dies", "dies", True), ("damage_taken", "damage taken", True),
        ("damage", "damage amount", False), ("damage_per_mana", "damage per mana*", False),
        ("counters_placed", "counters placed", False), ("life_amount", "life amount", False),
        ("power_change", "power change", False), ("toughness_change", "toughness change", False)]),
    ("mana-production", "Mana production", [
        ("mana_amount", "mana amount", False), ("observed_mana", "observed mana", False),
        ("any_colour", "any colour", False), ("produces_w", "produces W", False),
        ("produces_u", "produces U", False), ("produces_b", "produces B", False),
        ("produces_r", "produces R", False), ("produces_g", "produces G", False),
        ("produces_c", "produces C", False), ("restricted", "spending restricted", False),
        ("conditional", "conditional", False)]),
    ("mana-usage", "Mana usage", [
        ("affordable", "affordable", True), ("cost_total", "total mana cost", False),
        ("cost_generic", "generic cost", False), ("cost_w", "W pips", False),
        ("cost_u", "U pips", False), ("cost_b", "B pips", False), ("cost_r", "R pips", False),
        ("cost_g", "G pips", False), ("cost_c", "C pips", False),
        ("cost_reducer", "cost reducer", False), ("cost_tax", "cost tax", False)]),
    ("timing-costs", "Timing and non-mana costs", [
        ("instant_speed", "instant speed", False), ("tap_cost", "tap cost", False),
        ("sacrifice_cost", "sacrifice cost", False), ("life_cost", "life cost", False)]),
    ("interactions", "Interactions", [
        ("fires", "trigger fires", True), ("fires_pair", "A's event fires B's trigger†", False)]),
    ("side", "Side", [
        ("affected", "card affected", True), ("affects_you", "affects its controller", False),
        ("affects_opponent", "affects an opponent", False),
        ("affects_each", "affects each player", False)]),
    ("evasion-blocking", "Evasion and blocking", [("may_block", "may block", True)]),
    ("target-legality", "Target legality", [
        ("legal_target", "legal target", True),
        ("legal_target_protected", "legal target, protected", True)]),
    ("duration-repeatability", "Duration and repeatability", [
        ("pt_until_end_of_turn", "pump lasts until end of turn", True),
        ("until_end_of_turn", "lasts until end of turn", False),
        ("as_counter", "comes as a counter", False), ("repeatable", "repeatable", False)]),
    ("state-dependence", "State dependence", [
        ("spread", "outcome spread across boards", False)]),
]

#: The board questions whose answer the line states, against the ones the board decides.
LINE_STATES_ANSWER = {"damage_taken", "pt_until_end_of_turn", "affordable"}


class GainProbes:
    """The rung 1 and rung 1w probe scores, and the gain of e over a random vector."""

    def __init__(self) -> None:
        lad = csv("probe_ladder.csv")
        self.lad = lad[(lad.probe == "mlp") & lad.rung.isin(["1", "1w"])]
        self.kind = self.lad.groupby("target").kind.first()

    def stratum_for(self, target: str, board: bool) -> str:
        if board:
            return "card-disjoint"
        have = set(self.lad[self.lad.target == target].stratum)
        return "held-out" if "held-out" in have else "all" if "all" in have else "trained"

    def gains(self, target: str, board: bool) -> pd.Series:
        d = self.lad[(self.lad.target == target)
                     & (self.lad.stratum == self.stratum_for(target, board))]
        piv = d.pivot_table(index="checkpoint", columns="rung", values="score")
        if not {"1", "1w"} <= set(piv.columns):
            return pd.Series(dtype=float)
        return (piv["1"] - piv["1w"]).dropna()


class GainTarget(NamedTuple):
    """One probed target of ``GAIN_FAMILIES``."""

    family: str
    family_title: str
    target: str
    label: str
    board: bool  # a board question, rather than a line property


@dataclass(frozen=True)
class GainTargets:
    """The targets probed, grouped as the chart draws them."""

    board_auc: list[GainTarget]  # sorted by median gain, largest first
    board_r2: list[GainTarget]
    #: ``(title, targets, span)`` per heatmap block; ``span`` is the block's largest gain.
    blocks: list[tuple[str, list[GainTarget], float]]

    @classmethod
    def of(cls, gp: GainProbes) -> GainTargets:
        kind = gp.kind
        targets = [GainTarget(family, title, t, label, board)
                   for family, title, rows in GAIN_FAMILIES for t, label, board in rows
                   if t in kind.index and not gp.gains(t, board).empty]

        def of_kind(board: bool, k: str) -> list[GainTarget]:
            return [r for r in targets if r.board == board and kind[r.target] == k]

        board_auc = sorted(of_kind(True, "binary"),
                           key=lambda r: gp.gains(r.target, True).median(), reverse=True)
        return cls(board_auc, of_kind(True, "amount"),
                   [("Yes/no line properties: AUC gain × 100", of_kind(False, "binary"), 0.5),
                    ("Amounts a line states: R² gain × 100", of_kind(False, "amount"), 1.0)])


def family_rows(rows: list[GainTarget], span: float, y: float) -> tuple[list, float]:
    """One block's lines from ``y``: a family title wherever the family changes, then a line
    per target; and the y below the last."""
    layout, family = [], None
    for row in rows:
        if row.family != family:
            layout.append((y, "family", row.family_title))
            y += 0.8
            family = row.family
        layout.append((y, "target", (row.target, row.label, span)))
        y += 1
    return layout, y


def gain_heatmap_layout(blocks: list) -> tuple[list, float]:
    """``(y, "block" | "family" | "target", payload)`` per line of the heatmap, and the y
    below the last."""
    layout = []
    y = 0.0
    for block_title, rows, span in blocks:
        if rows:
            layout.append((y, "block", block_title))
            entries, y = family_rows(rows, span, y + 1.1)
            layout += entries
            y += 0.6
    return layout, y


def board_rows(targets: GainTargets) -> tuple[list, float | None]:
    """``(y, target)`` per board question, the AUC ones first and the R² ones below a gap;
    and the y of the rule between them, if there are R² ones."""
    rows_y, yy = [], 0.0
    for r in targets.board_auc:
        rows_y.append((yy, r))
        yy += 1
    if not targets.board_r2:
        return rows_y, None
    yy += 0.6
    rule_y = yy - 0.8
    for r in targets.board_r2:
        rows_y.append((yy, r))
        yy += 1
    return rows_y, rule_y


def label_board_rows(sax, gp: GainProbes, rows_y: list) -> None:
    """Each board question's name, R² ones marked, dies in bold."""
    sax.set_yticks([yy for yy, _ in rows_y],
                   [r.label + ("  (R²)" if gp.kind[r.target] == "amount" else "")
                    for _, r in rows_y])
    for tick, (_, r) in zip(sax.get_yticklabels(), rows_y):
        tick.set_fontweight("bold" if r.target == "dies" else "normal")
    sax.set_ylim(rows_y[-1][0] + 0.55, -0.55)


def draw_board_gains(sax, gp: GainProbes, targets: GainTargets, names: list[str]) -> None:
    """The board questions: one marker per checkpoint, the AUC ones sorted by median gain,
    the three whose answer the line states shaded, the R² ones below."""
    rows_y, rule_y = board_rows(targets)
    for yy, r in rows_y:
        if r.target in LINE_STATES_ANSWER:
            band(sax, yy, "#efe9f7", 0.45)
        strip(sax, yy, StripRow("", gp.gains(r.target, True), spread=0.32, ms=5.5), names)
    if rule_y is not None:
        sax.axhline(rule_y, color=GRAY, lw=0.6)
    label_board_rows(sax, gp, rows_y)
    sax.axvline(0, color=INK, lw=0.8)
    sax.grid(axis="y", visible=False)
    sax.set_xlabel("rung 1 − rung 1w: AUC gain, or R² gain for damage taken")
    sax.set_title("Board questions, card-disjoint records, sorted by median gain; shaded: the "
                  "line states the answer", fontsize=9, fontweight="normal", color=INK_SOFT)
    sax.legend(handles=checkpoint_handles(names), fontsize=7.6, loc="upper left",
               bbox_to_anchor=(1.01, 1.02))


@dataclass(frozen=True)
class GainGrid:
    """The heatmap's lines, its columns ``(checkpoint, label, width)`` and their x, its
    colour scale and the y of the column labels."""

    layout: list
    columns: list
    xs: list[float]
    norm: object
    top: float


def gain_cells(diff: pd.Series, span: float, grid: GainGrid) -> list:
    """One target's cells, ``(x, cell)``: the gain × 100, coloured on the block's span."""
    cells = [None if name not in diff.index else HeatCell(
        GAIN_CMAP(grid.norm(diff[name] / span)), f"{100 * diff[name]:.0f}",
        abs(diff[name] / span) > 0.62) for name, _, _ in grid.columns]
    return zip(grid.xs, cells)


def draw_line_gains(ax, gp: GainProbes, grid: GainGrid) -> None:
    """The line properties: one heatmap block per kind of answer, a column per checkpoint."""
    for yy, row_kind, payload in grid.layout:
        if row_kind == "block":
            ax.text(-0.75 - 9.0, yy + 0.15, payload, ha="left", va="center", fontsize=9.4,
                    fontweight="bold", color=INK)
        elif row_kind == "family":
            ax.text(-0.75, yy + 0.1, payload, ha="right", va="center", fontsize=8.4,
                    fontweight="bold", color=INK_SOFT)
        else:
            target, label, span = payload
            heat_row(ax, yy, gain_cells(gp.gains(target, False), span, grid),
                     HeatRowStyle(7.4, 0.8, "#eeeeee", 0.5))
            ax.text(-0.75, yy, label, ha="right", va="center", fontsize=8.2, color=INK)
    column_headers(ax, zip([(name, label) for name, label, _ in grid.columns], grid.xs),
                   HeaderStyle(grid.top, grid.top + 0.45, 5.5, 8))


def width_names(ax, grid: GainGrid) -> None:
    """Under the column labels, the name of each group of columns: gen-1 or a width of e."""
    widths = [width for _, _, width in grid.columns]
    for width, members in width_groups(widths, grid.xs, (None, *WIDTHS)):
        ax.text(np.mean(members), grid.top - 6.4,
                "gen-1" if width is None else f"e width {width}", ha="center", va="bottom",
                fontsize=8.8, fontweight="bold",
                color=INK_SOFT if width is None else WIDTH_COLOUR[width])


def gain_colourbar(fig, norm, height: float) -> None:
    """The cell colour's scale, read as AUC or R² gain, in the bottom-left corner."""
    cax = fig.add_axes([0.07, 0.62 / height, 0.18, 0.1 / height])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=GAIN_CMAP, norm=norm), cax=cax,
                       orientation="horizontal", ticks=[-1, 0, 1])
    bar.ax.set_xticklabels(["−50\n−100", "0\n0", "+50\n+100"], fontsize=7.2)
    bar.ax.set_title("cell colour: gain × 100", fontsize=7.4, color=INK_SOFT)
    bar.ax.text(-0.13, -0.55, "AUC\nR²", transform=bar.ax.transAxes, ha="right", va="top",
                fontsize=7.2, color=INK_SOFT)


def gain_texts(fig, height: float, largest_board_gain: float) -> None:
    """The figure's headline and its footnote."""
    fig.text(0.01, 1 - 0.12 / height, "e adds far more than a random vector of its width on "
             f"what a line states, and at most {largest_board_gain:.2f} of AUC\non what the "
             "board decides: deaths, blocks, triggers, targets and the affected gate",
             ha="left", va="top", fontsize=10.8, color=INK, fontweight="bold")
    fig.text(0.3, 0.12 / height, "Cells: (rung 1 − rung 1w) × 100, MLP probe, line properties on "
             "held-out lines (* trained lines only, † all interaction\npairs). A random vector's "
             "R² falls below zero, so an amount's gain can pass 100. gen-1 is probed on its own "
             "corpus.", fontsize=7.4, color=INK_SOFT)


def gain_heights(targets: GainTargets, grid: GainGrid, y: float) -> dict[str, float]:
    """The figure's bands, top to bottom, in inches: title, strip, gap, heatmap, footnote."""
    unit = 0.215  # inches per heatmap row
    head = 7.0  # column labels and width names above the first block
    strip_rows = len(targets.board_auc) + (len(targets.board_r2) + 0.6
                                           if targets.board_r2 else 0)
    return dict(title=0.85, strip=0.36 * strip_rows + 0.2, strip_foot=0.8,
                heat=unit * (y - grid.top + head), foot=1.0)


def e_over_random() -> None:
    """Rung 1 minus rung 1w per target and checkpoint: what e adds over a random vector.

    Rung 1 is the MLP probe on the board plus e (board targets, card-disjoint records) or
    on e alone (line properties, held-out lines); rung 1w replaces e with a fixed random
    vector of the same width. Binary targets are AUC differences, amounts R² differences.
    The board questions sit on top as a strip, one marker per checkpoint, sorted by their
    median gain, with the three whose answer the line states shaded. The line properties
    sit below as a heatmap split by kind, so that a colour always means one unit: the
    yes/no block runs to the AUC's largest possible gain, 0.5, and the amount block to 1.
    """
    gp = GainProbes()
    targets = GainTargets.of(gp)
    columns = [("gen-1", "gen-1", None)] + [(name, label, w) for w, name, label in
                                            gen2_checkpoints(gp.lad.checkpoint)]
    layout, y = gain_heatmap_layout(targets.blocks)
    grid = GainGrid(layout, columns, grouped_positions([w for _, _, w in columns], 0.45),
                    matplotlib.colors.Normalize(-1, 1), -1.25)
    heights = gain_heights(targets, grid, y)
    height = sum(heights.values())
    fig = plt.figure(figsize=(9.6, height))
    strip_bottom = heights["foot"] + heights["heat"] + heights["strip_foot"]
    sax = fig.add_axes([0.3, strip_bottom / height, 0.52, heights["strip"] / height])
    draw_board_gains(sax, gp, targets, ["gen-1"] + gen2(gp.lad.checkpoint))
    ax = fig.add_axes([0.3, heights["foot"] / height, 0.69, heights["heat"] / height])
    draw_line_gains(ax, gp, grid)
    width_names(ax, grid)
    ax.set_xlim(-0.55, grid.xs[-1] + 0.55)
    ax.set_ylim(y - 0.6, grid.top - 7.0)
    ax.axis("off")
    gain_texts(fig, height, max(gp.gains(r.target, True).max() for r in targets.board_auc
                                if r.target not in LINE_STATES_ANSWER))
    gain_colourbar(fig, grid.norm, height)
    save(fig, "e-over-random")
