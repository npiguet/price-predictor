"""The sweeps: damage on a spell and a trigger, affordability and board size.

Its figures are drawn for the gen-2 record (the damage sweeps) and the knowledge-probes
record (other-sweeps); their titles state each record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from chart_style import WIDTH_COLOUR, save
from lineage import CHECKPOINTS, WIDTH_OF, WIDTHS
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from make_charts_parts.checkpoints import (
    NO_COPY_RUNS,
    checkpoint_marker,
    gen2,
    present,
    run_line,
    run_of,
    short,
    stage_of,
)
from make_charts_parts.data import csv, on_rule
from make_charts_parts.legend import line_handles
from make_charts_parts.strips import Callout, callout
from make_charts_parts.style import GEN1_GRAY, INK, INK_SOFT, NO_COPIES_GRAY, darker

#: The damage sweep's arms without copies, one grey each, lightest the earliest inputs.
NO_ARMS_GREY = {"e64 (earlier inputs)": "#bdbdbd", "e64": "#8a8a8a", "e128": "#4f4f4f"}


def _sweep_panel(ax, s: pd.DataFrame, names: list[str]) -> None:
    """One damage-sweep panel over grey wrong-side quadrants; ✓ marks a curve on the rule."""
    for (x0, x1), (y0, y1) in (((0.5, 3.5), (0.5, 1)), ((3.5, 8.5), (0, 0.5))):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#e4e4e4", lw=0, zorder=0))
    ax.text(0.7, 0.96, "wrong side:\npredicted to die", fontsize=7.5, color=INK_SOFT, va="top")
    ax.text(8.3, 0.04, "wrong side:\npredicted to survive", fontsize=7.5, color=INK_SOFT,
            ha="right")
    for name in names:
        d = s[s.checkpoint == name].sort_values("value")
        right_side = on_rule(d)
        line = run_line(name)
        style = checkpoint_marker(name, 5.5 if right_side else 4.5)
        style.update(line, lw=2.2 if right_side else 1.0)
        if stage_of(name) == "none":
            # The grey arms without copies are dotted like every arm and tell apart by
            # their shade, lightest the earliest inputs.
            grey = NO_ARMS_GREY.get(name, NO_COPIES_GRAY)
            style.update(ls=":", lw=1.6, color=grey, mec=darker(grey, 0.25))
        elif stage_of(name) == "gen-1":
            style.update(ls="-", lw=1.4)
        ax.plot(d.value, d.prediction, **style,
                alpha=1.0 if right_side else 0.55, zorder=3 if right_side else 2,
                label=("✓ " if right_side else "    ") + short(name))
    ax.axvline(3.5, color="black", lw=0.8)
    ax.axhline(0.5, color="black", lw=0.8)
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(1, 9))
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=2.6)


#: The marks of a damage sweep chart, below its first line.
SWEEP_KEY = ("✓ and bold: every point on the rule's side of an even chance\n(dotted ▲ arm, "
             "dashed ■ A run, solid ● B run; filled the kept epoch, hollow the last)")


@dataclass(frozen=True)
class SweepChart:
    """A damage sweep's chart: the sweep it draws, its file name, x label and title."""

    sweep: str
    chart: str
    xlabel: str
    title: str
    title_y: float


def sweep_chart(spec: SweepChart) -> None:
    """A damage sweep of every checkpoint, one panel per width and one for no copies.

    The rule kills a toughness-4 target from 4 damage up, so a curve is on the right
    side below one half left of the step and above one half right of it, however soft.
    """
    s = csv("sweeps.csv")
    s = s[s.sweep == spec.sweep]
    available = set(s.checkpoint)
    panels = [("without lethality copies", None, present(["gen-1", *NO_COPY_RUNS], available))]
    for width in WIDTHS:
        names = [n for n in gen2(available, copies_only=True) if WIDTH_OF[run_of(n)] == width]
        if names:
            panels.append((f"{width}-wide e, with copies", width, names))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, sharey=True)
    for ax, (panel, width, names) in zip(axes.flat, panels):
        _sweep_panel(ax, s, names)
        ax.set_title(panel, color=WIDTH_COLOUR.get(width, INK))
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel(spec.xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("predicted death,\ntoughness-4 target")
    fig.subplots_adjust(wspace=0.55, hspace=0.25)
    fig.suptitle(spec.title, x=0.01, ha="left", y=spec.title_y)
    save(fig, spec.chart)


def damage_sweep() -> None:
    sweep_chart(SweepChart("damage_spell", "damage-sweep", "NumDmg$ of the spell",
                           f"Damage sweep: the rule kills from 4 damage up. {SWEEP_KEY}", 0.98))


def damage_sweep_triggered() -> None:
    """The damage sweep on 20 triggered damage abilities, laid out as the spell's sweep.

    The sweep sets every literal ``NumDmg$`` of the acting text, which on a trigger sits
    in the sub-ability its ``Execute$`` names; the trigger's description keeps the amount
    it was collected with. The target's toughness is fixed at 4, so the rule's step is
    between 3 and 4 damage, as on the spell.
    """
    sweep_chart(SweepChart(
        "damage_triggered", "damage-sweep-triggered", "NumDmg$ in the trigger's sub-ability line",
        "Damage sweep on a triggered ability, whose amount sits in a sub-ability's "
        "script line: with copies, every checkpoint's\npredicted death rises with it. "
        f"The rule kills from 4 damage up. {SWEEP_KEY}", 1.0))


def other_sweeps() -> None:
    s = csv("sweeps.csv")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    names = gen2(s[s.sweep == "affordability"].checkpoint)
    affordability = s[(s.sweep == "affordability") & (s.value <= 8)]
    for name in names:
        d = affordability[affordability.checkpoint == name]
        ax.plot(d.value, d.prediction, marker=checkpoint_marker(name)["marker"], ms=3,
                **run_line(name), alpha=0.9)
    for v, n in affordability.groupby("value").records.max().items():
        ax.text(v, -0.06, str(n), ha="center", fontsize=7, color=INK_SOFT)
    ax.axhline(0.5, color="black", lw=1.2)
    ax.text(0.1, 0.51, "even chance", fontsize=8, va="bottom")
    top = affordability[affordability.checkpoint.isin(names)]
    top = top.loc[top.prediction.idxmax()]
    if top.prediction >= 0.5:
        callout(ax, (top.value, top.prediction),
                Callout(top.checkpoint, -14, 14, "right",
                        f"{top.checkpoint}: {top.prediction:.3f}"))
    ax.set_ylim(-0.1, 1)
    ax.set_xlabel("untapped mana given to the acting player (items per point below)")
    ax.set_ylabel("predicted affordable verdict")
    ax.set_title("Affordability sweep, every gen-2 checkpoint")
    board = present(CHECKPOINTS, s[s.sweep == "board_size"].checkpoint)
    for name in gen2(board) + (["gen-1"] if "gen-1" in set(s.checkpoint) else []):
        d = s[(s.checkpoint == name) & (s.sweep == "board_size")]
        ax2.plot(d.value, d.prediction, **{**run_line(name), "lw": 1.8 if name == "gen-1"
                                           else 1.1}, alpha=0.85)
    ax2.plot([0, 8], [0, 8], color="black", lw=1.0, ls="--")
    ax2.plot([0, 8], [0, 1.6], color=INK_SOFT, lw=1.0, ls=(0, (1, 2)))
    ax2.text(1.75, 2.35, "one death per creature\n(the rule)", fontsize=8)
    ax2.text(7.9, 1.72, "a fifth of a death per creature", fontsize=8, ha="right",
             color=INK_SOFT)
    ax2.text(5.5, 0.2, "gen-1", fontsize=8, color=GEN1_GRAY)
    # The rule leaves the scale at three creatures; its value at eight sits at the edge.
    ax2.annotate("the rule at 8 creatures:\n8 deaths, off the scale", (8, 2.98),
                 xytext=(8, 2.05), ha="right", va="center", fontsize=8, color=INK,
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0,
                                 relpos=(1.0, 1.0)))
    ax2.set_xlabel("opposing creatures on the board")
    ax2.set_ylabel("predicted deaths summed over the board")
    ax2.set_title("Board-size sweep, a sweeper in the acting slot")
    ax2.set_ylim(0, 3)
    widths = sorted({WIDTH_OF[run_of(n)] for n in names if stage_of(n) != "none"})
    fig.legend(handles=line_handles(widths) + [Line2D([], [], color=GEN1_GRAY, lw=1.8,
                                                      label="gen-1")],
               loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.07), fontsize=8.5)
    save(fig, "other-sweeps")
