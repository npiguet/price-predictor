"""The diagrams' shared drawing: rcParams, ink and meaning colours, the canvas and the
primitives every diagram is built from (a box, a text, an arrow, a badge, a tag, a
titled box), each taking its coordinates as one tuple and its style as keywords."""

from __future__ import annotations

from functools import partial

import chart_style
import matplotlib.pyplot as plt
from chart_style import shade as tint
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.monospace": ["Consolas", "DejaVu Sans Mono"],
    "font.size": 10,
})

# Ink and surfaces. Text always wears these, never a meaning colour.
INK = "#1f2430"
SOFT = "#4b5263"
MUTED = "#7b8191"
RULE = "#c9ccd3"
PANEL = "#f4f5f7"
WHITE = "#ffffff"
# Meanings that recur across the diagrams. None of them shares a hue with the
# width colours: rose, violet, crimson and slate.
PROBE = "#c23b6e"        # where a probe reads, and the card-disjoint stratum
ABLATE = "#6b4fb3"       # what an ablation replaces, gen-3's changes, the game-disjoint stratum
DEFECT = "#b3261e"       # a collector defect in the gen-2 corpus
TRAIN_ONLY = "#8a8f9c"   # parts that exist only while training
STRUCT = "#39475c"       # model structure: encoder, trunk


save = partial(chart_style.save, pad_inches=0.12)


def canvas(width: float, height: float, scale: float = 0.62, bottom: float = 0.0):
    """A blank figure whose data units are equal on both axes."""
    # At the saving dpi, so text measured on the canvas is the text that is saved:
    # hinting rounds glyph advances differently at different resolutions.
    fig = plt.figure(figsize=(width * scale, (height - bottom) * scale), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(bottom, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


#: A box's style: a white rounded rectangle with a thin rule edge.
BOX = dict(fc=WHITE, ec=RULE, lw=1.0, ls="-", radius=0.18, z=2)
#: A text's style: ink, centred, sans-serif.
TEXT = dict(size=10, colour=INK, weight="normal", ha="center", va="center", mono=False,
            style="normal", z=6)
#: An arrow's style: soft ink, a filled head.
ARROW = dict(colour=SOFT, lw=1.3, ls="-", head=9, rad=0.0, shrink=2.0, z=4, style="-|>")
#: A badge's style: a rose circle, as where a probe reads.
BADGE = dict(colour=PROBE, r=0.26, size=9.5, z=8)
#: A tag's style; its colour is always given.
TAG = dict(size=8.5, ha="left", z=7)
#: A titled box's text layout: the title ``title_gap`` below the top edge, the body
#: ``body_gap`` below it, both ``pad`` in from the left; the rest of its style is BOX's.
TITLED = dict(pad=0.22, title_gap=0.35, body_gap=0.7, title_size=9.6, body_size=8.1,
              linespacing=1.28)


def box(ax, rect, **style):
    """A rounded rectangle ``(x, y, w, h)``, its lower-left corner at ``(x, y)``; ``style``
    overrides ``BOX``."""
    o = {**BOX, **style}
    patch = FancyBboxPatch(rect[:2], *rect[2:],
                           boxstyle=f"round,pad=0,rounding_size={o['radius']}",
                           fc=o["fc"], ec=o["ec"], lw=o["lw"], ls=o["ls"], zorder=o["z"])
    ax.add_patch(patch)
    return patch


def text(ax, xy, s, **style):
    """``s`` at ``xy``; ``style`` overrides ``TEXT``, and any other keyword goes to
    ``ax.text``."""
    o = {**TEXT, **style}
    extra = {k: v for k, v in o.items() if k not in TEXT}
    # Forge's script keys end in "$", which matplotlib would read as mathtext.
    return ax.text(*xy, s.replace("$", r"\$"), fontsize=o["size"], color=o["colour"],
                   fontweight=o["weight"], ha=o["ha"], va=o["va"],
                   family="monospace" if o["mono"] else "sans-serif", fontstyle=o["style"],
                   zorder=o["z"], **extra)


def arrow(ax, start, end, **style):
    """An arrow from ``start`` to ``end``; ``style`` overrides ``ARROW``."""
    o = {**ARROW, **style}
    patch = FancyArrowPatch(start, end, arrowstyle=o["style"], mutation_scale=o["head"],
                            color=o["colour"], lw=o["lw"], ls=o["ls"], shrinkA=o["shrink"],
                            shrinkB=o["shrink"], connectionstyle=f"arc3,rad={o['rad']}",
                            zorder=o["z"], capstyle="round", joinstyle="round")
    ax.add_patch(patch)
    return patch


def badge(ax, xy, label, **style):
    """A filled circle carrying a short label, such as a probe rung; ``style`` overrides
    ``BADGE``."""
    o = {**BADGE, **style}
    ax.add_patch(Circle(xy, o["r"], fc=o["colour"], ec=WHITE, lw=1.4, zorder=o["z"]))
    text(ax, (xy[0], xy[1] - 0.01), label, size=o["size"], colour=WHITE, weight="bold",
         z=o["z"] + 1)


def tag(ax, xy, label, **style):
    """A small pill naming the kind of a part, such as "training only"; ``style`` gives its
    ``colour`` and overrides ``TAG``."""
    o = {**TAG, **style}
    return ax.text(*xy, label, fontsize=o["size"], color=o["colour"], ha=o["ha"],
                   va="center", fontweight="bold", zorder=o["z"],
                   bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5",
                             fc=tint(o["colour"], 0.12), ec="none"))


def titled_box(ax, rect, texts: tuple[str, str], **style):
    """A box ``(x, y, w, h)`` holding ``(title, body)``: a bold title and a soft body below
    it; ``style`` overrides ``TITLED`` and ``BOX``."""
    o = {**TITLED, **style}
    box(ax, rect, **{k: v for k, v in o.items() if k not in TITLED})
    x, y, _, h = rect
    title, body = texts
    text(ax, (x + o["pad"], y + h - o["title_gap"]), title, size=o["title_size"],
         weight="bold", ha="left")
    text(ax, (x + o["pad"], y + h - o["body_gap"]), body, size=o["body_size"], colour=SOFT,
         ha="left", va="top", linespacing=o["linespacing"])
