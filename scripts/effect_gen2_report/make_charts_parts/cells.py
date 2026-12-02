"""Grids of cells: the 8×8 death heatmaps and the tables of coloured numbers."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import numpy as np
from _lib.style import GRAY
from matplotlib.patches import Rectangle

from make_charts_parts.checkpoints import checkpoint_marker
from make_charts_parts.style import DEATH_CMAP, INK


def rule_staircase(ax, offset: float = 0.0) -> None:
    """Outline the cells where the hit reaches the toughness (row ≥ column)."""
    xs, ys = [-0.5], [-0.5]
    for k in range(8):
        xs += [k + 0.5, k + 0.5]
        ys += [k - 0.5 + offset, k + 0.5 + offset]
    ax.plot(xs, ys, color="black", lw=1.2)


def colourbar(fig, axes, **kwargs) -> None:
    sm = matplotlib.cm.ScalarMappable(cmap=DEATH_CMAP, norm=matplotlib.colors.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=kwargs.pop("shrink", 0.7), label="predicted death",
                 **kwargs)


def heatmap(ax, grid: np.ndarray, title: str = "", xlabel: str = "", ylabel: str = "",
            cmap=DEATH_CMAP, norm=None):
    """An 8×8 grid indexed from 1; on the predicted-death scale unless ``norm`` is given."""
    scale = dict(norm=norm) if norm is not None else dict(vmin=0, vmax=1)
    image = ax.imshow(grid, cmap=cmap, origin="upper", **scale)
    ax.set_xticks(range(8), range(1, 9))
    ax.set_yticks(range(8), range(1, 9))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(False)
    return image


@dataclass(frozen=True)
class HeatCell:
    """One cell of a table of coloured numbers."""

    colour: object
    text: str
    white_text: bool  # the colour is dark enough to need it
    bold: bool = False


def heat_row(ax, y: float, xs: list[float], cells: list[HeatCell | None], size: float,
             edge_lw: float, missing_edge: str, missing_lw: float, missing_glyph: str = "") -> None:
    """One row of unit cells at ``xs``; a ``None`` cell is an empty white one."""
    for x, cell in zip(xs, cells):
        if cell is None:
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white",
                                   edgecolor=missing_edge, lw=missing_lw))
            if missing_glyph:
                ax.text(x, y, missing_glyph, ha="center", va="center", fontsize=8, color=GRAY)
            continue
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=cell.colour,
                               edgecolor="white", lw=edge_lw))
        ax.text(x, y, cell.text, ha="center", va="center", fontsize=size,
                fontweight="bold" if cell.bold else "normal",
                color="white" if cell.white_text else INK)


def column_headers(ax, columns: list[tuple[str, str]], xs: list[float], label_y: float,
                   marker_y: float, marker_ms: float, size: float) -> None:
    """Over each ``(checkpoint, label)`` column, its marker and its label read upward."""
    for (name, label), x in zip(columns, xs):
        ax.plot(x, marker_y, clip_on=False, **checkpoint_marker(name, marker_ms))
        ax.text(x, label_y, label, rotation=90, ha="center", va="bottom", fontsize=size,
                color=INK)
