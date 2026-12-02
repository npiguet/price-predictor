"""e against a random vector of its width, per target and checkpoint."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import WIDTHS

from make_charts_parts.cells import HeatCell, column_headers, heat_row
from make_charts_parts.checkpoints import gen2, gen2_checkpoints
from make_charts_parts.data import csv
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.strips import band, grouped_positions, strip, width_groups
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


def gain_heatmap_layout(blocks: list) -> tuple[list, float]:
    """``(y, "block" | "family" | "target", payload)`` per line of the heatmap, and the y
    below the last."""
    layout = []
    y = 0.0
    for block_title, rows, span in blocks:
        if not rows:
            continue
        layout.append((y, "block", block_title))
        y += 1.1
        family = None
        for fam, fam_title, target, label, board in rows:
            if fam != family:
                layout.append((y, "family", fam_title))
                y += 0.8
                family = fam
            layout.append((y, "target", (target, label, span)))
            y += 1
        y += 0.6
    return layout, y


def draw_board_gains(sax, gp: GainProbes, board_auc: list, board_r2: list,
                     names: list[str]) -> None:
    """The board questions: one marker per checkpoint, the AUC ones sorted by median gain,
    the three whose answer the line states shaded, the R² ones below."""
    rows_y = []
    yy = 0.0
    for r in board_auc:
        rows_y.append((yy, r))
        yy += 1
    if board_r2:
        yy += 0.6
        rule_y = yy - 0.8
        for r in board_r2:
            rows_y.append((yy, r))
            yy += 1
    for yy, (_, _, target, label, _) in rows_y:
        if target in LINE_STATES_ANSWER:
            band(sax, yy, "#efe9f7", 0.45)
        strip(sax, yy, gp.gains(target, True), names, spread=0.32, ms=5.5)
    if board_r2:
        sax.axhline(rule_y, color=GRAY, lw=0.6)
    sax.set_yticks([yy for yy, _ in rows_y],
                   [label + ("  (R²)" if gp.kind[target] == "amount" else "")
                    for _, (_, _, target, label, _) in rows_y])
    for tick, (_, (_, _, target, _, _)) in zip(sax.get_yticklabels(), rows_y):
        tick.set_fontweight("bold" if target == "dies" else "normal")
    sax.set_ylim(rows_y[-1][0] + 0.55, -0.55)
    sax.axvline(0, color=INK, lw=0.8)
    sax.grid(axis="y", visible=False)
    sax.set_xlabel("rung 1 − rung 1w: AUC gain, or R² gain for damage taken")
    sax.set_title("Board questions, card-disjoint records, sorted by median gain; shaded: the "
                  "line states the answer", fontsize=9, fontweight="normal", color=INK_SOFT)
    sax.legend(handles=checkpoint_handles(names), fontsize=7.6, loc="upper left",
               bbox_to_anchor=(1.01, 1.02))


def draw_line_gains(ax, gp: GainProbes, layout: list, columns: list, xs: list[float],
                    norm, top: float) -> None:
    """The line properties: one heatmap block per kind of answer, a column per checkpoint."""
    for yy, row_kind, payload in layout:
        if row_kind == "block":
            ax.text(-0.75 - 9.0, yy + 0.15, payload, ha="left", va="center", fontsize=9.4,
                    fontweight="bold", color=INK)
            continue
        if row_kind == "family":
            ax.text(-0.75, yy + 0.1, payload, ha="right", va="center", fontsize=8.4,
                    fontweight="bold", color=INK_SOFT)
            continue
        target, label, span = payload
        diff = gp.gains(target, False)
        cells = [None if name not in diff.index else HeatCell(
            GAIN_CMAP(norm(diff[name] / span)), f"{100 * diff[name]:.0f}",
            abs(diff[name] / span) > 0.62) for name, _, _ in columns]
        heat_row(ax, yy, xs, cells, 7.4, 0.8, "#eeeeee", 0.5)
        ax.text(-0.75, yy, label, ha="right", va="center", fontsize=8.2, color=INK)
    column_headers(ax, [(name, label) for name, label, _ in columns], xs, top, top + 0.45, 5.5,
                   8)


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
    kind = gp.kind
    targets = [(family, title, t, label, board) for family, title, rows in GAIN_FAMILIES
               for t, label, board in rows if t in kind.index and not gp.gains(t, board).empty]
    board_auc = sorted([r for r in targets if r[4] and kind[r[2]] == "binary"],
                       key=lambda r: gp.gains(r[2], True).median(), reverse=True)
    board_r2 = [r for r in targets if r[4] and kind[r[2]] == "amount"]
    blocks = [("Yes/no line properties: AUC gain × 100",
               [r for r in targets if not r[4] and kind[r[2]] == "binary"], 0.5),
              ("Amounts a line states: R² gain × 100",
               [r for r in targets if not r[4] and kind[r[2]] == "amount"], 1.0)]
    columns = [("gen-1", "gen-1", None)] + [(name, label, w) for w, name, label in
                                            gen2_checkpoints(gp.lad.checkpoint)]
    widths = [width for _, _, width in columns]
    xs = grouped_positions(widths, 0.45)
    layout, y = gain_heatmap_layout(blocks)
    unit = 0.215  # inches per heatmap row
    top, head = -1.25, 7.0  # column labels and width names above the first block
    strip_rows = len(board_auc) + (len(board_r2) + 0.6 if board_r2 else 0)
    heights = dict(title=0.85, strip=0.36 * strip_rows + 0.2, strip_foot=0.8,
                   heat=unit * (y - top + head), foot=1.0)
    height = sum(heights.values())
    fig = plt.figure(figsize=(9.6, height))
    strip_bottom = heights["foot"] + heights["heat"] + heights["strip_foot"]
    sax = fig.add_axes([0.3, strip_bottom / height, 0.52, heights["strip"] / height])
    draw_board_gains(sax, gp, board_auc, board_r2, ["gen-1"] + gen2(gp.lad.checkpoint))
    ax = fig.add_axes([0.3, heights["foot"] / height, 0.69, heights["heat"] / height])
    norm = matplotlib.colors.Normalize(-1, 1)
    draw_line_gains(ax, gp, layout, columns, xs, norm, top)
    for width, members in width_groups(widths, xs, (None, *WIDTHS)):
        ax.text(np.mean(members), top - 6.4, "gen-1" if width is None else f"e width {width}",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold",
                color=INK_SOFT if width is None else WIDTH_COLOUR[width])
    ax.set_xlim(-0.55, xs[-1] + 0.55)
    ax.set_ylim(y - 0.6, top - head)
    ax.axis("off")
    largest_board_gain = max(gp.gains(r[2], True).max() for r in board_auc
                             if r[2] not in LINE_STATES_ANSWER)
    fig.text(0.01, 1 - 0.12 / height, "e adds far more than a random vector of its width on "
             f"what a line states, and at most {largest_board_gain:.2f} of AUC\non what the "
             "board decides: deaths, blocks, triggers, targets and the affected gate",
             ha="left", va="top", fontsize=10.8, color=INK, fontweight="bold")
    cax = fig.add_axes([0.07, 0.62 / height, 0.18, 0.1 / height])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(cmap=GAIN_CMAP, norm=norm), cax=cax,
                       orientation="horizontal", ticks=[-1, 0, 1])
    bar.ax.set_xticklabels(["−50\n−100", "0\n0", "+50\n+100"], fontsize=7.2)
    bar.ax.set_title("cell colour: gain × 100", fontsize=7.4, color=INK_SOFT)
    bar.ax.text(-0.13, -0.55, "AUC\nR²", transform=bar.ax.transAxes, ha="right", va="top",
                fontsize=7.2, color=INK_SOFT)
    fig.text(0.3, 0.12 / height, "Cells: (rung 1 − rung 1w) × 100, MLP probe, line properties on "
             "held-out lines (* trained lines only, † all interaction\npairs). A random vector's "
             "R² falls below zero, so an amount's gain can pass 100. gen-1 is probed on its own "
             "corpus.", fontsize=7.4, color=INK_SOFT)
    save(fig, "e-over-random")
