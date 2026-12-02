"""What probes read from e alone: line properties and the linear probes against gen-1.

Its figures are drawn for the knowledge-probes record (line-properties) and the gen-2
record (embedding-probes); their titles state each record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import pandas as pd
from _lib.style import GRAY
from chart_style import save
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import checkpoint_marker, gen2, present, run_colour
from make_charts_parts.data import csv
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.strips import (
    StripFrame,
    StripPanel,
    StripRow,
    band,
    draw_strip_panel,
    offsets,
    strip_frame,
    top_down,
)
from make_charts_parts.style import INK_SOFT

LINE_TARGETS = [("tap_cost", "tap cost"), ("sacrifice_cost", "sacrifice cost"),
                ("instant_speed", "instant speed"), ("repeatable", "repeatable")]


LINE_AMOUNTS = [("cost_total", "total mana cost"), ("damage", "damage amount"),
                ("counters_placed", "counters placed"), ("power_change", "power change"),
                ("toughness_change", "toughness change")]


#: The probes record's state-dependence label, drawn below the amounts.
LINE_STATE = [("spread", "outcome spread\nacross boards")]


@dataclass(frozen=True)
class LineScores:
    """Mean probe scores by ``(target, checkpoint, stratum, rung)``, the checkpoints drawn and
    a panel's left edge, on which a value below it is drawn."""

    score: pd.Series
    names: list[str]
    lo: float = 0.0


def draw_line_row(ax, y: float, target: str, scores: LineScores) -> None:
    """Per checkpoint, a line from its trained-line score to its held-out one, and the
    random vector's held-out score as a grey tick."""
    where = offsets(scores.names, 0.36)
    for name in scores.names:
        yy = y + where[name]
        trained = scores.score.get((target, name, "trained", "1"))
        held = scores.score.get((target, name, "held-out", "1"))
        width = scores.score.get((target, name, "held-out", "1w"))
        colour = run_colour(name)
        ax.plot([trained, held], [yy, yy], color=colour, lw=1.6, zorder=2)
        ax.plot(trained, yy, "o", ms=3.5, color=colour, zorder=3)
        ax.plot(max(held, scores.lo), yy, zorder=4, **checkpoint_marker(name, 6.5))
        ax.plot(max(width, scores.lo), yy, "|", ms=7, mew=1.8, color=GRAY, zorder=3)


def draw_line_panel(ax, targets: list[tuple[str, str]], scores: LineScores,
                    chance: float) -> None:
    """One panel of targets, alternate rows shaded; the outcome spread, a label of the
    text's outcomes rather than a stated amount, set apart below a rule."""
    if targets[-1] in LINE_STATE:
        ax.axhline(0.5, color=INK_SOFT, lw=0.8)
        ax.text(1.0, 0.47, "state dependence", fontsize=7.8, color=INK_SOFT,
                style="italic", va="top", ha="right")
    for i, (y, (target, _)) in enumerate(top_down(targets)):
        band(ax, y, "#f6f6f6" if i % 2 else "white", half=0.45)
        draw_line_row(ax, y, target, scores)
    strip_frame(ax, [t[1] for t in targets],
                StripFrame(xlim=(scores.lo, 1.01), top=0.5,
                           tick_style=dict(fontsize=9.5, fontweight="bold")))
    ax.axvline(chance, color="black", lw=1.2)


def line_properties() -> None:
    """Trained-line score to held-out-line score per checkpoint, the random vector beside."""
    lad = csv("probe_ladder.csv")
    d = lad[(lad.probe == "mlp") & lad.stratum.isin(["trained", "held-out"])
            & lad.rung.isin(["1", "1w"])]
    names = present(["gen-1", "e64-lethality", "e128-lethality", "e256-lethality", "B64 last",
                     "B128 last", "B256 last"], d.checkpoint)
    scores = LineScores(d.groupby(["target", "checkpoint", "stratum", "rung"]).score.mean(),
                        names)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 7.2),
                             gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.38})
    for ax, targets, lo, chance in ((axes[0], LINE_TARGETS, 0.42, 0.5),
                                    (axes[1], LINE_AMOUNTS + LINE_STATE, -0.55, 0.0)):
        targets = [t for t in targets if t[0] in set(d.target)]
        draw_line_panel(ax, targets, replace(scores, lo=lo), chance)
    axes[0].set_xlabel("AUC (0.5 = chance)")
    axes[1].set_xlabel("R² (0 = the amount's mean)")
    axes[0].set_title("Yes/no properties")
    axes[1].set_title("Amounts")
    handles = checkpoint_handles(names)
    handles += [Line2D([], [], marker="o", ms=3.5, color=INK_SOFT, ls="-", lw=1.6,
                       label="small dot: trained lines; large marker: held-out lines"),
                Line2D([], [], marker="|", ms=8, mew=1.8, color=GRAY, ls="none",
                       label="random vector of the same width, held-out lines")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06),
               fontsize=8.5)
    fig.suptitle("Line properties read from e alone by an MLP probe: from trained lines (dot) to "
                 "lines the model never saw (marker)", x=0.01, ha="left", y=0.99)
    save(fig, "line-properties")


#: The embedding-probe targets transcribed for gen-1, with each one's label.
EMBEDDING_ROWS = [("API type", "API type", "accuracy"), ("line kind", "line kind", "accuracy"),
                  ("cost_mana", "mana cost", "R²"), ("amt_damage", "damage amount", "R²"),
                  ("amt_counters", "counters amount", "R²"), ("amt_life", "life amount", "R²"),
                  ("amt_cards", "cards amount", "R²"), ("amt_power", "power amount", "R²")]


def embedding_probes_gen1() -> None:
    """Linear probes on e, all texts, for gen-1 and every gen-2 checkpoint; the
    participation ratio beneath.

    Gen-1's row in ``embedding_probes.csv`` holds exactly the eight targets drawn here.
    """
    e = csv("embedding_probes.csv")
    g3 = csv("gate3.csv").set_index("checkpoint")
    names = ["gen-1"] + gen2(e.checkpoint)
    score = e.pivot_table(index="target", columns="checkpoint", values="score")
    fig = plt.figure(figsize=(11.2, 7.6))
    grid = fig.add_gridspec(2, 1, height_ratios=[len(EMBEDDING_ROWS), 1.25], hspace=0.32)
    ax, pax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])

    def gen1_against_gen2(values: pd.Series):
        def note(a, y: float) -> None:
            gen2_values = values[[n for n in names if n != "gen-1"]]
            a.text(1.01, y, f"gen-1 {values['gen-1']:.2f}\ngen-2 {gen2_values.min():.2f} to "
                   f"{gen2_values.max():.2f}", transform=a.get_yaxis_transform(), fontsize=7.8,
                   color=INK_SOFT, va="center", linespacing=1.25)
        return note

    rows = [StripRow(f"{label}, {metric}", score.loc[target],
                     band_colour="#f6f6f6" if i % 2 else "white", band_half=0.45, spread=0.36,
                     ms=6, extra=gen1_against_gen2(score.loc[target]))
            for i, (target, label, metric) in enumerate(EMBEDDING_ROWS)]
    draw_strip_panel(ax, StripPanel(rows, names, xlim=(0, 1), top=0.5))
    ax.set_xlabel("linear probe on e, all texts: accuracy for the two kinds, R² for the "
                  "cost and the amounts")
    ax.set_title("What a linear probe reads from e", pad=10)
    pr = g3.participation_ratio
    draw_strip_panel(pax, StripPanel(
        [StripRow("participation ratio", pr, band_colour=None, ms=6,
                  extra=gen1_against_gen2(pr))], names, xlim=(0, 13), top=0.5))
    pax.set_xlabel("participation ratio: the number of equally weighted directions that "
                   "would give e's spread of variance")
    pax.set_title("How many directions e spreads over", pad=8)
    fig.legend(handles=checkpoint_handles(names), loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.04), fontsize=8.3)
    fig.suptitle("A linear probe reads a line's kind, cost and amounts better from every gen-2 "
                 "checkpoint's e than from gen-1's,\nand gen-2's e spreads over about two to "
                 "three times as many directions", x=0.01, ha="left", y=1.0)
    save(fig, "embedding-probes")
