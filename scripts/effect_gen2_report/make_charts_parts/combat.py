"""Combat: the combat grids, the keyword checks and gate 2 by keyword.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import save
from matplotlib.patches import Patch, Rectangle

from make_charts_parts.cells import GridLabels, colourbar, heatmap, rule_staircase
from make_charts_parts.checkpoints import gen2, present
from make_charts_parts.data import WRONG_STEP_CHECKPOINT, WRONG_STEP_KEYWORDS, by_checkpoint, csv
from make_charts_parts.strips import Callout, StripChart, StripPanel, StripRow, strip_chart
from make_charts_parts.style import DIVERGING_CMAP, INK

#: The checkpoint whose combat grids the gen-2 record's combat section describes.
COMBAT_GRID_CHECKPOINT = "B64 last"


def combat_grids() -> None:
    """Plain grids on the death map; keyword grids as their change from the plain ones."""
    c = csv("combat_grids.csv")
    name = COMBAT_GRID_CHECKPOINT

    def grid(variant: str, reads: str) -> np.ndarray:
        d = c[(c.checkpoint == name) & (c.variant == variant) & (c.reads == reads)]
        return d.pivot(index="striker_power", columns="struck_toughness",
                       values="predicted_death").values

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2))
    for ax, reads, title, ylabel, xlabel in (
            (axes[0][0], "blocker", "Blocker's death, no keyword", "attacker's power",
             "blocker's toughness"),
            (axes[0][1], "attacker", "Attacker's death, no keyword", "blocker's power",
             "attacker's toughness")):
        heatmap(ax, grid("none", reads),
                GridLabels(title + "\n(rule: dies below the staircase)", xlabel, ylabel))
        rule_staircase(ax)
    norm = matplotlib.colors.TwoSlopeNorm(0, -1, 1)
    for ax, variant, reads, title, ylabel, xlabel in (
            (axes[1][0], "attacker-deathtouch", "blocker",
             "Attacker has deathtouch: change in\nthe blocker's death (rule: +1 above\n"
             "the staircase, 0 below)", "attacker's power", "blocker's toughness"),
            (axes[1][1], "attacker-first-strike", "attacker",
             "Attacker has first strike, first-strike\nstep: change in its death (rule: −1\n"
             "below the staircase, 0 above)", "blocker's power", "attacker's toughness")):
        diff = grid(variant, reads) - grid("none", reads)
        im = heatmap(ax, diff, GridLabels("", xlabel, ylabel),
                     dict(cmap=DIVERGING_CMAP, norm=norm))
        ax.set_title(title, fontsize=9.5)
        for i in range(8):
            for j in range(8):
                text = f"{diff[i, j]:+.1f}".replace("-", "−")
                ax.text(j, i, "0" if text[1:] == "0.0" else text, ha="center", va="center",
                        fontsize=6.5, color="white" if abs(diff[i, j]) > 0.6 else INK)
        rule_staircase(ax)
    fig.subplots_adjust(hspace=0.3, wspace=0.3)
    colourbar(fig, axes[0], shrink=0.85, pad=0.03)
    fig.colorbar(im, ax=axes[1], shrink=0.85, pad=0.03,
                 label="change in predicted death\nwith the keyword")
    fig.suptitle(f"Combat grids of {name}: predicted death over 40 real one-on-one blocks per "
                 "cell.\nRead with the base record's damage assignment, stale after the edit: the "
                 "first-strike and power-axis\nreadings may understate what the model knows",
                 x=0.01, ha="left", y=0.99)
    save(fig, "combat-grids")


#: Each combat keyword check: label, variant, creature read, cells, and the rule's answer.
#: The cells are those where the keyword changes the rule's answer.
def _combat_checks(c: pd.DataFrame) -> list[tuple]:
    pw, tg = c.striker_power, c.struck_toughness
    lethal, short_ = pw >= tg, pw < tg
    second = (pw < tg) & (tg <= 2 * pw)
    return [
        ("indestructible blocker\nblocker's death on lethal hits",
         "blocker-indestructible", "blocker", lethal, 0),
        ("deathtouch attacker\nblocker's death on hits short of lethal",
         "attacker-deathtouch", "blocker", short_, 1),
        ("double-strike attacker, second hit\nblocker's death, lethal only as two",
         "attacker-double-strike-second-hit", "blocker", second, 1),
        ("first-strike attacker, first-strike step\nattacker's death on the blocker's lethal "
         "hits", "attacker-first-strike", "attacker", lethal, 0),
        ("first-strike blocker, first-strike step\nblocker's death on the attacker's lethal hits",
         "blocker-first-strike", "blocker", lethal, 0),
    ]


def combat_keywords() -> None:
    """How far each keyword moves the predicted death toward the rule's answer."""
    c = csv("combat_grids.csv")
    names = gen2(c.checkpoint)
    rows = []
    for label, variant, reads, cells, rule in _combat_checks(c):
        plain = c[(c.variant == "none") & (c.reads == reads) & cells]
        kw = c[(c.variant == variant) & (c.reads == reads) & cells]
        p = plain.groupby("checkpoint").predicted_death.mean()
        k = kw.groupby("checkpoint").predicted_death.mean()
        callouts = ()
        if variant == "attacker-double-strike-second-hit":
            callouts = (Callout("A64 last", 10, 10), Callout("B64 last", 10, -12))
        if variant.endswith("first-strike"):
            callouts = (Callout("e64 (earlier inputs)", 10, 6),)
        rows.append(StripRow(label, ((k - p) / (rule - p)).dropna(), callouts=callouts))
    panel = StripPanel(rows, names, refs=((0, "keyword ignored"), (1, "the rule's full change")),
                       xlim=(-0.15, 1.12), ref_lw=1.0, ref_colour=INK,
                       tick_style=dict(fontsize=8.5))
    strip_chart(panel, StripChart(
        "combat-keywords", (10.4, 5.6),
        "share of the rule's change the keyword produces: (with − without) / "
        "(rule − without),\nmean predicted death over the cells where the keyword "
        "changes the rule's answer",
        "Does a keyword move the predicted death as far as the rule says? One marker "
        "per checkpoint"))


def gate2_heatmap() -> None:
    """Gate 2 as a strip per keyword, the band showing what sampling alone would spread."""
    g = csv("gate2.csv")
    names = gen2(g.checkpoint)
    kws = ["lifelink", "indestructible", "trample", "first_strike", "deathtouch", "infect",
           "double_strike"]
    g = g[~((g.checkpoint == WRONG_STEP_CHECKPOINT) & g.keyword.isin(WRONG_STEP_KEYWORDS))]
    n = g.groupby("keyword").qualifying_records.median().astype(int)

    def sampling_band(med: float, half: float):
        def draw(ax, y):
            ax.add_patch(Rectangle((med - half, y - 0.4), 2 * half, 0.8, color="#dedede", lw=0,
                                   zorder=1))
            ax.plot([med, med], [y - 0.4, y + 0.4], color=GRAY, lw=1.0, zorder=2)
        return draw

    callouts = {"first_strike": (Callout("A256 best", -12, -8, "right", "A256 best = last"),),
                "double_strike": (Callout("B64 best", 12, 12), Callout("B64 last", 12, 10))}
    rows = []
    for kw in kws:
        d = by_checkpoint(g[g.keyword == kw]).agreement_pct
        med = d[present(names, d.index)].median()
        half = 196 * np.sqrt(med / 100 * (1 - med / 100) / n[kw])
        rows.append(StripRow(f"{kw.replace('_', ' ')}\n{n[kw]:,} records", d, band_colour=None,
                             spread=0.32, callouts=callouts.get(kw, ()),
                             extra=sampling_band(med, half)))

    def gate_line(ax) -> None:
        ax.axvline(70, color="black", lw=1.2)
        ax.text(70, len(kws) - 0.4, " gate passes from 70%", fontsize=8, va="bottom")

    strip_chart(StripPanel(rows, names, xlim=(40, 101), bottom=-0.6, finish=gate_line),
                StripChart("gate2-keywords", (10.4, 5.2),
                           "direction agreement, %: how often a keyword moves the prediction "
                           "the way it moves the real outcome",
                           "Gate 2 by keyword, one marker per checkpoint: a spread wider than "
                           "the grey band is the model's, not sampling's",
                           extra_handles=(Patch(color="#dedede",
                                                label="median ± 95% sampling half-width"),)))
