"""The gen-2 charts' shared style: rcParams, inks, the stage encodings and the colour maps.

Imported first by every other module, so the rcParams are set before any figure."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from _lib.style import use_probe_style

use_probe_style()
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "legend.frameon": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "figure.titleweight": "bold",
})

INK, INK_SOFT = "#222222", "#555555"

# A run's phase in its width's line: the arm, run A (full rate), run B (a tenth).
PHASE_SHADE = {"arm": 0.62, "A": 0.82, "B": 1.0}

STAGE_MARKER = {"arm": "^", "A": "s", "B": "o"}

STAGE_LINE = {"arm": ":", "A": "--", "B": "-"}

STAGE_NAME = {"arm": "arm", "A": "A run, full rate", "B": "B run, a tenth of the rate"}

NO_COPIES_GRAY = "#9a9a9a"

#: Stage colours for the noisy per-epoch curves, where line styles cannot be followed: one
#: panel per width already gives the width, so every stage is a solid curve of its own colour.
STAGE_CURVE = {"none": NO_COPIES_GRAY, "arm": "#cc79a7", "A": "#d55e00", "B": "#1f1f1f"}

#: Per-epoch curves that must keep the width's hue mark the stage by lightness instead.
STAGE_CURVE_SHADE = {"arm": 0.4, "A": 0.68, "B": 1.0}

EARLIER_GRAY = "#c8c8c8"

GEN1_GRAY = "#4d4d4d"

#: Diverging map for a change of either sign: red below the neutral grey, purple above.
#: It stays off the three width hues and off a red-green pair.
DIVERGING_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "diverging", ["#a3302b", "#e3a39b", "#f4f4f4", "#b5a3d6", "#46277f"])


#: Sequential map for "better", kept off the three width hues.
BETTER_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "better", ["#f4f1f8", "#cdbfe0", "#8f73bd", "#4b2a86", "#2a1550"])


#: Diverging map for "e against a random vector": red below zero, purple above.
GAIN_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "gain", ["#b2342f", "#e8a49c", "#f3f3f3", "#b9a6d8", "#4b2a86"])


#: Hand-placed label offsets of one record's chart: ``(dx, dy, ha)`` in points per key.
LabelOffsets = dict[object, tuple[float, float, str]]

#: Non-width colours for categories that are not checkpoints (rungs, scopes, distances).
PURPLE, PURPLE_SOFT, SLATE = "#5b3a8e", "#b39ddb", "#3d3d3d"


def darker(colour, amount: float = 0.3) -> tuple:
    """``colour`` blended toward black by ``amount``."""
    return tuple((1 - amount) * np.array(matplotlib.colors.to_rgb(colour)))


def _oklch_to_srgb(lightness: float, chroma: float, hue_deg: float):
    """One OKLCh colour as sRGB in 0..1, or None when no screen can show it."""
    a = chroma * np.cos(np.radians(hue_deg))
    b = chroma * np.sin(np.radians(hue_deg))
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = np.array([
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076381450 * s_,
    ])
    if linear.min() < -1e-4 or linear.max() > 1 + 1e-4:
        return None
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * linear ** (1 / 2.4) - 0.055)


def _death_colourmap() -> matplotlib.colors.ListedColormap:
    """Perceived lightness rises evenly from 0 to 1; the hue flips from blue to orange at 0.5.

    Built in OKLCh, a perceptually uniform colour space, so the two hues meet at the
    same perceived brightness and the break marks the even-odds line without a jump in
    brightness. A saturated blue still looks brighter than an orange of the same
    lightness, so the chroma tapers toward the break, where both hues meet muted.
    Chroma is lowered further only where a colour falls outside the sRGB gamut.
    """
    colours = []
    for v in np.linspace(0, 1, 256):
        lightness = 0.22 + 0.75 * v
        hue = 255.0 if v < 0.5 else 62.0
        chroma = 0.08 + 0.08 * min(1.0, abs(v - 0.5) / 0.3)
        rgb = _oklch_to_srgb(lightness, chroma, hue)
        while rgb is None:
            chroma -= 0.002
            rgb = _oklch_to_srgb(lightness, chroma, hue)
        colours.append(tuple(rgb))
    return matplotlib.colors.ListedColormap(colours, name="death")


DEATH_CMAP = _death_colourmap()
