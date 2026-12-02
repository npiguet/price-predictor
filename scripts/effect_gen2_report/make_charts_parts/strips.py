"""Strip panels: rows of one marker per checkpoint, the first row on top."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import save
from lineage import WIDTHS

from make_charts_parts.checkpoints import checkpoint_marker
from make_charts_parts.legend import side_legend
from make_charts_parts.style import EARLIER_GRAY, INK, INK_SOFT


def top_down(items) -> list[tuple[int, object]]:
    """``(y, item)`` with the first item on the top row."""
    return [(len(items) - 1 - i, item) for i, item in enumerate(items)]


def band(ax, y: float, colour: str = "#f6f6f6", half: float = 0.42) -> None:
    """The shaded background of one row."""
    ax.axhspan(y - half, y + half, color=colour, lw=0, zorder=0)


@dataclass(kw_only=True)
class StripFrame:
    """How a chart of rows drawn by ``top_down`` is finished: each reference line
    ``(x, label)`` named above the top row, the limits and the row labels' style."""

    refs: tuple = ()
    xlim: tuple | None = None
    top: float = 0.1
    bottom: float = -0.5
    ref_lw: float = 1.2
    ref_colour: str = "black"  # the reference lines' labels
    tick_style: dict = dataclass_field(default_factory=dict)


def strip_frame(ax, labels: list[str], frame: StripFrame) -> None:
    """Finish a chart of rows drawn by ``top_down``: the row labels, the reference lines
    and no grid across the rows."""
    n = len(labels)
    for x, label in frame.refs:
        ax.axvline(x, color="black", lw=frame.ref_lw)
        ax.text(x, n - 0.45, label, ha="center", va="bottom", fontsize=8,
                color=frame.ref_colour)
    ax.set_yticks(range(n), list(labels)[::-1], **frame.tick_style)
    ax.set_ylim(frame.bottom, n - frame.top)
    if frame.xlim is not None:
        ax.set_xlim(*frame.xlim)
    ax.grid(axis="y", visible=False)


@dataclass(frozen=True)
class Callout:
    """A label with a leader line on one checkpoint's marker of a row, drawn if it has one."""

    checkpoint: str
    dx: float
    dy: float
    ha: str = "left"
    text: str | None = None  # the checkpoint's name unless given


@dataclass
class StripRow:
    """One row of a strip panel: a marker per checkpoint at its value."""

    label: str
    values: pd.Series
    band_colour: str | None = "#f6f6f6"
    band_half: float = 0.42
    spread: float = 0.3
    ms: float = 6.5
    muted: bool = False
    alpha: float = 1.0
    callouts: tuple[Callout, ...] = ()
    tick_colour: str | None = None
    #: Drawn after the band and under the markers: ``extra(ax, y)``.
    extra: Callable | None = None


@dataclass
class StripPanel(StripFrame):
    """Rows of one marker per checkpoint, the first row on top, with reference lines."""

    rows: list[StripRow]
    names: list[str]
    setup: Callable | None = None  # ``setup(ax)`` before the rows
    finish: Callable | None = None  # ``finish(ax)`` after the frame


def draw_strip_row(ax, y: float, row: StripRow, names: list[str]) -> None:
    """One row at ``y``: its band, its extra, a marker per checkpoint and its callouts."""
    if row.band_colour:
        band(ax, y, row.band_colour, row.band_half)
    if row.extra:
        row.extra(ax, y)
    points = strip(ax, y, row, names)
    for c in row.callouts:
        if c.checkpoint in points:
            callout(ax, points[c.checkpoint], c)


def colour_ticks(ax, rows: list[StripRow]) -> None:
    """Colour each row's label that names a colour of its own."""
    for tick, row in zip(ax.get_yticklabels()[::-1], rows):
        if row.tick_colour:
            tick.set_color(row.tick_colour)


def draw_strip_panel(ax, panel: StripPanel) -> None:
    """Draw ``panel``'s rows, their callouts and its frame onto ``ax``."""
    if panel.setup:
        panel.setup(ax)
    for y, row in top_down(panel.rows):
        draw_strip_row(ax, y, row, panel.names)
    strip_frame(ax, [row.label for row in panel.rows], panel)
    colour_ticks(ax, panel.rows)
    if panel.finish:
        panel.finish(ax)


@dataclass(frozen=True)
class StripChart:
    """A strip panel's figure: its file name, size, axis label and title."""

    name: str
    figsize: tuple
    xlabel: str
    title: str
    title_pad: float = 16
    title_style: dict | None = None
    legend_anchor: tuple = (1.01, 1.0)
    extra_handles: tuple = ()


def strip_chart(panel: StripPanel, chart: StripChart) -> None:
    """A strip panel alone on a figure, with the checkpoint legend at its side."""
    fig, ax = plt.subplots(figsize=chart.figsize)
    draw_strip_panel(ax, panel)
    ax.set_xlabel(chart.xlabel)
    side_legend(ax, panel.names, chart.legend_anchor, chart.extra_handles)
    ax.set_title(chart.title, pad=chart.title_pad, **(chart.title_style or {}))
    save(fig, chart.name)


def grouped_positions(groups: list, gap: float) -> list[float]:
    """One position per item, 1 apart, with ``gap`` more wherever the group changes."""
    out, x = [], 0.0
    for i, group in enumerate(groups):
        if i and group != groups[i - 1]:
            x += gap
        out.append(x)
        x += 1
    return out


def width_groups(widths: list, positions: list[float], order=WIDTHS) -> list[tuple]:
    """``(width, its positions)`` for each width in ``order`` that holds any."""
    return [(w, members) for w in order
            if (members := [p for wi, p in zip(widths, positions) if wi == w])]


def offsets(names: list[str], spread: float = 0.3) -> dict[str, float]:
    """A fixed vertical offset per checkpoint, earliest on top, so a row reads in order."""
    if len(names) == 1:
        return {names[0]: 0.0}
    return dict(zip(names, np.linspace(spread, -spread, len(names))))


def callout(ax, xy: tuple[float, float], spec: Callout) -> None:
    """A small label with a leader line, for a checkpoint the text names."""
    ax.annotate(spec.text or spec.checkpoint, xy, xytext=(spec.dx, spec.dy),
                textcoords="offset points", fontsize=7.5, color=INK, ha=spec.ha, va="center",
                zorder=6,
                arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.6, shrinkA=0, shrinkB=3))


def strip_marker(name: str, row: StripRow) -> dict:
    """``plot`` keywords for one checkpoint's marker on ``row``: greyed out on a muted row."""
    style = checkpoint_marker(name, row.ms)
    if row.muted:
        style.update(color=EARLIER_GRAY, mec=GRAY, alpha=0.8)
        if style.get("mfc") not in (None, "white"):
            style["mfc"] = EARLIER_GRAY
    elif row.alpha < 1:
        style["alpha"] = row.alpha
    return style


def strip(ax, y: float, row: StripRow, names: list[str]) -> dict[str, tuple[float, float]]:
    """One marker per checkpoint at ``y`` plus its fixed offset; returns each point."""
    where = offsets(names, row.spread)
    points = {}
    for name in names:
        if name in row.values.index and not pd.isna(row.values[name]):
            points[name] = (row.values[name], y + where[name])
            ax.plot(*points[name], zorder=4, **strip_marker(name, row))
    return points
