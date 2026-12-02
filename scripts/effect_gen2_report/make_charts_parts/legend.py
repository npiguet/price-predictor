"""Legend entries explaining the checkpoint markers and run lines."""

from __future__ import annotations

from chart_style import WIDTH_COLOUR
from lineage import WIDTH_OF
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import is_hollow, run_of, stage_of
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


def point_handle(label: str, **style) -> Line2D:
    """A legend entry drawn as one marker, no line."""
    return Line2D([], [], ls="none", label=label, **style)


def colour_handles(names, stages: set[str]) -> list:
    """One entry per width of e among ``names``, then one per stage shape they hold."""
    widths = sorted({WIDTH_OF[run_of(n)] for n in names if stage_of(n) in ("arm", "A", "B")})
    handles = [point_handle(f"{w}-wide e", marker="s", ms=8, color=WIDTH_COLOUR[w])
               for w in widths]
    return handles + [point_handle(STAGE_NAME[s], marker=STAGE_MARKER[s], ms=7, mfc=INK_SOFT,
                                   mec=INK_SOFT) for s in ("arm", "A", "B") if s in stages]


def grey_handles(names, stages: set[str]) -> list:
    """The grey markers among ``names``: arms without copies, the earlier inputs, gen-1."""
    handles = []
    if "none" in stages:
        handles.append(point_handle("arm without copies", marker="^", ms=7,
                                    color=NO_COPIES_GRAY, mec="#666666"))
    if "e64 (earlier inputs)" in names:
        handles.append(point_handle("e64 (earlier inputs)", marker="^", ms=7,
                                    color=EARLIER_GRAY, mec="#666666"))
    if "gen-1" in stages:
        handles.append(point_handle("gen-1", marker="X", ms=7, color=GEN1_GRAY))
    return handles


def fill_handles() -> list:
    """Kept epoch filled, last epoch hollow."""
    return [point_handle("kept epoch: filled", marker="o", ms=7, mfc=INK_SOFT, mec=INK_SOFT),
            point_handle("last epoch: hollow", marker="o", ms=7, mfc="white", mec=INK_SOFT,
                         mew=1.2)]


def checkpoint_handles(names, fill: bool = True) -> list:
    """Legend entries explaining the markers of ``names``: widths, stages, kept and last."""
    stages = {stage_of(n) for n in names}
    handles = colour_handles(names, stages) + grey_handles(names, stages)
    if fill and any(is_hollow(n) for n in names):
        handles += fill_handles()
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
