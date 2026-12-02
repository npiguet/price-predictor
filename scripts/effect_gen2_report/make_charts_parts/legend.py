"""Legend entries explaining the checkpoint markers and run lines."""

from __future__ import annotations

from chart_style import WIDTH_COLOUR
from lineage import WIDTH_OF
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import is_merged, run_of, stage_of
from make_charts_parts.style import (
    EARLIER_GRAY,
    GEN1_GRAY,
    INK_SOFT,
    NO_COPIES_GRAY,
    STAGE_LINE,
    STAGE_MARKER,
    STAGE_NAME,
)


def side_legend(ax, names, anchor=(1.01, 1.0), extra_handles=()) -> None:
    ax.legend(handles=[*checkpoint_handles(names), *extra_handles], fontsize=8,
              loc="upper left", bbox_to_anchor=anchor)


def checkpoint_handles(names, fill: bool = True) -> list:
    """Legend entries explaining the markers of ``names``: widths, stages, kept and last."""
    stages = {stage_of(n) for n in names}
    widths = sorted({WIDTH_OF[run_of(n)] for n in names if stage_of(n) in ("arm", "A", "B")})
    handles = [Line2D([], [], marker="s", ls="none", ms=8, color=WIDTH_COLOUR[w],
                      label=f"{w}-wide e") for w in widths]
    handles += [Line2D([], [], marker=STAGE_MARKER[s], ls="none", ms=7, mfc=INK_SOFT,
                       mec=INK_SOFT, label=STAGE_NAME[s]) for s in ("arm", "A", "B")
                if s in stages]
    if "none" in stages:
        handles.append(Line2D([], [], marker="^", ls="none", ms=7, color=NO_COPIES_GRAY,
                              mec="#666666", label="arm without copies"))
    if "e64 (earlier inputs)" in names:
        handles.append(Line2D([], [], marker="^", ls="none", ms=7, color=EARLIER_GRAY,
                              mec="#666666", label="e64 (earlier inputs)"))
    if "gen-1" in stages:
        handles.append(Line2D([], [], marker="X", ls="none", ms=7, color=GEN1_GRAY,
                              label="gen-1"))
    if fill and any(n.endswith(" last") and not is_merged(n) for n in names):
        handles += [Line2D([], [], marker="o", ls="none", ms=7, mfc=INK_SOFT, mec=INK_SOFT,
                           label="kept epoch: filled"),
                    Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=INK_SOFT,
                           mew=1.2, label="last epoch: hollow")]
    return handles


def stage_handles(style, stages=("arm", "A", "B"), label: str = "{}") -> list:
    """One legend entry per training stage drawn as ``style(stage)``, named ``label`` with the
    stage's name filled in."""
    return [Line2D([], [], label=label.format(STAGE_NAME[s]), **style(s)) for s in stages]


def line_handles(widths, stages=("arm", "A", "B"), no_copies: bool = True) -> list:
    """Legend entries for run lines: one per width hue and one per stage's line style."""
    handles = [Line2D([], [], color=WIDTH_COLOUR[w], lw=2.5, label=f"{w}-wide e")
               for w in widths]
    handles += stage_handles(lambda s: dict(color=INK_SOFT, ls=STAGE_LINE[s], lw=1.5), stages)
    if no_copies:
        handles.append(Line2D([], [], color=NO_COPIES_GRAY, lw=1.2, label="arm without copies"))
    return handles
