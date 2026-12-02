"""Grids of cells: the 8×8 death heatmaps and the tables of coloured numbers."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import numpy as np
from _lib.style import GRAY
from matplotlib.patches import Rectangle

from make_charts_parts.checkpoints import checkpoint_marker
from make_charts_parts.style import DEATH_CMAP, INK


def rule_staircase(ax) -> None:
    """Outline the cells where the hit reaches the toughness (row ≥ column)."""
    xs, ys = [-0.5], [-0.5]
    for k in range(8):
        xs += [k + 0.5, k + 0.5]
        ys += [k - 0.5, k + 0.5]
    ax.plot(xs, ys, color="black", lw=1.2)


def colourbar(fig, axes, **kwargs) -> None:
    sm = matplotlib.cm.ScalarMappable(cmap=DEATH_CMAP, norm=matplotlib.colors.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=kwargs.pop("shrink", 0.7), label="predicted death",
                 **kwargs)


@dataclass(frozen=True)
class GridLabels:
    """A heatmap's title and axis labels."""

    title: str = ""
    xlabel: str = ""
    ylabel: str = ""


#: The predicted-death scale every death grid is drawn on.
DEATH_SCALE = dict(cmap=DEATH_CMAP, vmin=0, vmax=1)


def heatmap(ax, grid: np.ndarray, labels: GridLabels = GridLabels(), scale: dict | None = None):
    """An 8×8 grid indexed from 1; on the predicted-death scale unless ``scale`` gives the
    ``imshow`` colour keywords."""
    image = ax.imshow(grid, origin="upper", **(scale or DEATH_SCALE))
    ax.set_xticks(range(8), range(1, 9))
    ax.set_yticks(range(8), range(1, 9))
    ax.set_xlabel(labels.xlabel)
    ax.set_ylabel(labels.ylabel)
    ax.set_title(labels.title)
    ax.grid(False)
    return image


@dataclass(frozen=True)
class HeatCell:
    """One cell of a table of coloured numbers."""

    colour: object
    text: str
    white_text: bool  # the colour is dark enough to need it
    bold: bool = False


@dataclass(frozen=True)
class HeatRowStyle:
    """How a table's cells are drawn: text size, white edge, and a missing cell's look."""

    size: float
    edge_lw: float
    missing_edge: str
    missing_lw: float
    missing_glyph: str = ""


def missing_cell(ax, x: float, y: float, style: HeatRowStyle) -> None:
    """An empty white cell, with the style's glyph if it has one."""
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white",
                           edgecolor=style.missing_edge, lw=style.missing_lw))
    if style.missing_glyph:
        ax.text(x, y, style.missing_glyph, ha="center", va="center", fontsize=8, color=GRAY)


def heat_row(ax, y: float, cells, style: HeatRowStyle) -> None:
    """One row of unit cells, ``cells`` holding ``(x, cell)``; a ``None`` cell is an empty
    white one."""
    for x, cell in cells:
        if cell is None:
            missing_cell(ax, x, y, style)
            continue
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=cell.colour,
                               edgecolor="white", lw=style.edge_lw))
        ax.text(x, y, cell.text, ha="center", va="center", fontsize=style.size,
                fontweight="bold" if cell.bold else "normal",
                color="white" if cell.white_text else INK)


@dataclass(frozen=True)
class HeaderStyle:
    """Where a table's column headers sit: the label's and the marker's y, their sizes."""

    label_y: float
    marker_y: float
    marker_ms: float
    size: float


def column_headers(ax, columns, style: HeaderStyle) -> None:
    """Over each column, ``columns`` holding ``((checkpoint, label), x)``, its marker and its
    label read upward."""
    for (name, label), x in columns:
        ax.plot(x, style.marker_y, clip_on=False, **checkpoint_marker(name, style.marker_ms))
        ax.text(x, style.label_y, label, rotation=90, ha="center", va="bottom",
                fontsize=style.size, color=INK)
