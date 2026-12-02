"""Diagram 5: the five shapes the training noise on e could take.

Drawn for the gen-2 record; its labels state that record's design.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from chart_style import shade as tint
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

from make_diagrams_parts.primitives import ABLATE, INK, MUTED, RULE, SOFT, STRUCT, save

NOISE = "#5e6370"  # the training noise: a darker shade of TRAIN_ONLY, read on a white panel


def _cloud(n: int = 260, seed: int = 7):
    """A schematic e cloud: elongated, tilted 30° off both coordinate axes."""
    rng = np.random.default_rng(seed)
    angle = np.radians(30)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    scale = np.diag([3.0, 0.55])
    points = rng.standard_normal((n, 2)) @ scale @ rot.T
    return points, rot @ scale @ scale @ rot.T


def _ellipse(ax, centre, shape: tuple, **kw):
    """The ``k``-sigma ellipse of ``cov`` around ``centre``, ``shape`` being ``(cov, k)``."""
    cov, k = shape
    values, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    ax.add_patch(Ellipse(centre, 2 * k * np.sqrt(values[1]), 2 * k * np.sqrt(values[0]),
                         angle=angle, **kw))


#: Each panel: its title, its caption and the shape of its noise.
NOISE_PANELS = [
    ("gen-1: a fixed noise", "0.05 per coordinate, whatever the\nspread. In gen-1's "
     "cache the noise\nis 0.40 long against vectors 53\nlong: under a hundredth",
     "fixed"),
    ("each e normalized to\none length first", "the noise cannot be escaped, but\nlength "
     "is lost and every consumer\nof the cache reads a new e", "sphere"),
    ("one level, sized to\nthe average spread", "rescaling e changes nothing, but\nthe "
     "long direction outruns the\nnoise and can carry a text key", "iso"),
    ("each coordinate sized\nto its own spread", "widening one axis no longer helps,\nbut "
     "a diagonal direction still\noutruns the noise", "axis"),
    ("the covariance of the\ne vectors (gen-2)", "the same noise-to-spread ratio\nalong "
     "every direction: no\nreshaping of e escapes it", "cov"),
]
#: Gen-2's noise ratio: the noise's spread over e's (the gen-2 record's noise design).
GEN2_NOISE_RATIO = 0.1
#: The noise is drawn at this ratio, far above gen-2's, so that every shape is visible.
NOISE_RATIO = 0.35
#: One text's e, the vector the noise is drawn around.
ANCHOR = np.array([2.2, 1.25])


def _noise_style() -> dict:
    return dict(fc=tint(NOISE, 0.28), ec=NOISE, lw=1.6, zorder=4, alpha=0.9)


def _fixed_noise(ax, centre, cov) -> None:
    ax.add_patch(Circle(centre, 0.14, **_noise_style()))
    ax.annotate("noise", centre, xytext=(26, 18), textcoords="offset points",
                fontsize=8.2, color=NOISE, arrowprops=dict(arrowstyle="-", color=NOISE,
                                                          lw=0.8))


def _sphere_noise(ax, centre, cov) -> None:
    ax.add_patch(Circle(centre, 0.6, **_noise_style()))


def _iso_noise(ax, centre, cov) -> None:
    ax.add_patch(Circle(centre, NOISE_RATIO * 2 * np.sqrt(np.trace(cov) / 2),
                        **_noise_style()))


def _axis_noise(ax, centre, cov) -> None:
    std = np.sqrt(np.diag(cov))
    ax.add_patch(Ellipse(centre, 2 * NOISE_RATIO * 2 * std[0], 2 * NOISE_RATIO * 2 * std[1],
                         **_noise_style()))


def _cov_noise(ax, centre, cov) -> None:
    _ellipse(ax, centre, (cov, NOISE_RATIO * 2), **_noise_style())


#: How each shape's noise is drawn around one e: ``draw(ax, centre, cov)``.
NOISE_DRAWERS = {"fixed": _fixed_noise, "sphere": _sphere_noise, "iso": _iso_noise,
                 "axis": _axis_noise, "cov": _cov_noise}


def _shown_cloud(ax, kind: str, cloud: tuple):
    """The cloud as the panel shows it, with its outline, and the e the noise sits on:
    normalized to one length on the sphere panel, as it is everywhere else."""
    points, cov = cloud
    if kind == "sphere":
        directions = points / np.linalg.norm(points, axis=1, keepdims=True)
        ax.add_patch(Circle((0, 0), 3.2, fc="none", ec=RULE, lw=0.8, ls="--", zorder=1))
        return 3.2 * directions, 3.2 * ANCHOR / np.linalg.norm(ANCHOR)
    _ellipse(ax, (0, 0), (cov, 2.0), fc="none", ec=MUTED, lw=0.9, ls="--", zorder=1)
    return points, ANCHOR


def _noise_panel(ax, panel: tuple, cloud: tuple) -> None:
    """One shape's panel: the cloud, one e and the noise around it, the title and caption."""
    title, body, kind = panel
    ax.set_aspect("equal")
    ax.set_xlim(-6.2, 6.2)
    ax.set_ylim(-4.6, 4.6)
    ax.axis("off")
    ax.axhline(0, color=RULE, lw=0.8, zorder=0)
    ax.axvline(0, color=RULE, lw=0.8, zorder=0)
    shown, centre = _shown_cloud(ax, kind, cloud)
    ax.scatter(shown[:, 0], shown[:, 1], s=5, color=tint(STRUCT, 0.4), lw=0, zorder=2)
    NOISE_DRAWERS[kind](ax, centre, cloud[1])
    ax.plot(*centre, "o", ms=3.5, color=INK, zorder=5)
    if kind == "cov":
        ax.add_patch(FancyBboxPatch((-6.0, -4.4), 12.0, 8.8, boxstyle="round,pad=0,"
                                    "rounding_size=0.5", fc="none", ec=ABLATE, lw=1.6,
                                    zorder=0))
    ax.set_title(title, fontsize=10, color=INK, fontweight="bold", pad=6)
    ax.text(0.5, -0.03, body, transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=SOFT, linespacing=1.3)


def _noise_legend(fig) -> None:
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=4, color=tint(STRUCT, 0.4),
                          label="e vectors (schematic cloud)"),
               plt.Line2D([], [], ls="--", color=MUTED, lw=0.9,
                          label="the cloud's spread, two standard deviations"),
               plt.Line2D([], [], marker="o", ls="none", ms=4, color=INK,
                          label="one text's e"),
               matplotlib.patches.Patch(fc=tint(NOISE, 0.28), ec=NOISE,
                                        label="the noise added to it in training, drawn at "
                                              f"{NOISE_RATIO / GEN2_NOISE_RATIO:g} times "
                                              f"gen-2's ratio of {GEN2_NOISE_RATIO:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.4, frameon=False,
               bbox_to_anchor=(0.5, 0.0))


def noise_shapes() -> None:
    """One panel per shape of the noise; the cloud is schematic, the noise exaggerated."""
    cloud = _cloud()
    fig, axes = plt.subplots(1, 5, figsize=(15.6, 4.9), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.27, wspace=0.08)
    for ax, panel in zip(axes, NOISE_PANELS):
        _noise_panel(ax, panel, cloud)
    _noise_legend(fig)
    fig.text(0.01, 0.97, "Five shapes for the training noise on e, and how the encoder can "
             "still escape each", fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.905, "A length penalty in the loss, the sixth option, has no shape of "
             "its own: it keeps gen-1's fixed noise and lets the penalty's weight set its "
             "effective size.", fontsize=8.6, color=MUTED, va="top")
    save(fig, "diagram-noise-shapes")
