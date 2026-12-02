"""Blocking, targeting and mana: evasion, target flips and colour pips.

Its figures are drawn for the knowledge-probes record; their titles state that record's
findings.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import save

from make_charts_parts.checkpoints import gen2, present
from make_charts_parts.data import by_checkpoint, csv
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.strips import (
    Callout,
    StripChart,
    StripPanel,
    StripRow,
    draw_strip_panel,
    strip_chart,
)
from make_charts_parts.style import DIVERGING_CMAP, INK, INK_SOFT

EVASION_ROWS = ["none", "flying", "horsemanship", "fear", "intimidate", "shadow",
                "unblockable", "protection-blocker", "protection-other"]


EVASION_COLUMNS = ["flying", "reach", "horsemanship", "shadow", "artifact", "black",
                   "shares-colour"]


def evasion_lifts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Median lift per cell, the count of checkpoints beating the no-keyword row, the rule,
    and the median of each checkpoint's lift divided by its no-keyword row's lift.

    A lift is the predicted chance of a block with the blocker trait divided by the chance
    with no trait, in the same attacker row and checkpoint; the gen-2 record's lift table
    reports its median over checkpoints, a run whose last epoch is its kept one once.
    """
    g = csv("evasion_grid.csv")
    names = gen2(g.checkpoint)
    lifts = {}
    for name in names:
        p = g[g.checkpoint == name].pivot(index="attacker_keyword", columns="blocker_trait",
                                          values="predicted_may_block")
        lifts[name] = p.div(p["none"], axis=0).loc[EVASION_ROWS, EVASION_COLUMNS]
    stack = np.stack([lifts[n].values for n in names])
    median = pd.DataFrame(np.median(stack, axis=0), EVASION_ROWS, EVASION_COLUMNS)
    beats = pd.DataFrame((stack > stack[:, [0], :]).sum(axis=0), EVASION_ROWS, EVASION_COLUMNS)
    relative = pd.DataFrame(np.median(stack / stack[:, [0], :], axis=0), EVASION_ROWS,
                            EVASION_COLUMNS)
    rule = g[g.checkpoint == names[-1]].pivot(index="attacker_keyword", columns="blocker_trait",
                                              values="rule_may_block")
    return median, beats, rule.loc[EVASION_ROWS, EVASION_COLUMNS], relative


def evasion_grid() -> None:
    """One heatmap of the median lift; the no-keyword row is what each column compares to.

    The text is the absolute lift; the colour is the lift against the reference row's in
    the same column, the comparison every reading of the grid makes, so the reference row
    itself is neutral.
    """
    median, beats, rule, relative = evasion_lifts()
    n = len(gen2(csv("evasion_grid.csv").checkpoint))
    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    norm = matplotlib.colors.TwoSlopeNorm(0, -1, 3)
    im = ax.imshow(np.log2(relative.values), cmap=DIVERGING_CMAP, norm=norm, aspect="auto")
    for i, row in enumerate(EVASION_ROWS):
        for j, col in enumerate(EVASION_COLUMNS):
            v = median.loc[row, col]
            dark = np.log2(relative.loc[row, col]) > 1.6
            text = f"×{v:.1f}" if v >= 1.95 else f"×{v:.2f}"
            ax.text(j, i - (0.1 if i else 0), text, ha="center", va="center", fontsize=9,
                    fontweight="bold", color="white" if dark else INK)
            if i:
                ax.text(j, i + 0.24, f"{beats.loc[row, col]}/{n}", ha="center", va="center",
                        fontsize=6.8, color="white" if dark else INK_SOFT)
            allowed = rule.loc[row, col]
            if allowed > 0:
                ax.add_patch(plt.Polygon([(j + 0.5, i - 0.5), (j + 0.18, i - 0.5),
                                          (j + 0.5, i - 0.18)], closed=True, lw=1.0,
                                         facecolor=INK if allowed >= 0.5 else "white",
                                         edgecolor=INK))
    ax.axhline(0.5, color="white", lw=4)
    ax.set_xticks(range(len(EVASION_COLUMNS)), EVASION_COLUMNS, rotation=30, ha="right")
    ax.set_yticks(range(len(EVASION_ROWS)), ["none (the reference row)"] + EVASION_ROWS[1:])
    ax.tick_params(length=0)
    ax.set_xlabel("trait given to the blocker")
    ax.set_ylabel("keyword granted to the attacker")
    ax.grid(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02,
                       label="colour: the cell's lift ÷ the top row's lift, same column")
    ticks = [-1, 0, 1, 2, 3]
    bar.set_ticks(ticks, labels=[f"×{2 ** t:g}" for t in ticks])
    ax.set_title("Evasion: how much a blocker trait lifts the predicted chance of a block (the "
                 f"text),\nmedian over {n} checkpoints. The colour compares each lift with the "
                 f"top row's in its column;\nn/{n} counts the checkpoints where the trait lifts "
                 "more against the keyword than against\na plain attacker. ◥ the rule allows the "
                 "block; ◥ hollow: only when the attacker is black too", fontsize=10, pad=10)
    save(fig, "evasion-grid")


def evasion_ranking() -> None:
    """Per attacker keyword: AUC of allowed over forbidden blocks, one marker per checkpoint."""
    r = csv("evasion_ranking.csv")
    keywords = [k for k in ["none", "flying", "horsemanship", "fear", "intimidate", "shadow",
                            "protection-other", "all rows"] if k in set(r.attacker_keyword)]
    names = gen2(r.checkpoint) + (["gen-1"] if "gen-1" in set(r.checkpoint) else [])
    rows = [StripRow("pooled over every row" if k == "all rows" else k,
                     by_checkpoint(r[r.attacker_keyword == k].dropna(subset=["auc"])).auc,
                     band_colour="#f0f0f0" if k == "all rows" else "#f8f8f8")
            for k in keywords]
    panel = StripPanel(rows, names, refs=((0.5, "chance"),), xlim=(0.15, 1.0))
    strip_chart(panel, StripChart(
        "evasion-ranking", (10.2, 5.0),
        "AUC: allowed blocks ranked above forbidden ones (0.5 = chance)",
        "Does the model rank the blocks each evasion keyword allows above the ones it "
        "forbids?"))


#: Rows resting on fewer items than this are drawn faint: too few to weigh.
FEW = 20


def target_flips() -> None:
    """The change in predicted legality of a legal target when its one condition breaks.

    One marker per checkpoint at its own after − before, so a checkpoint's two readings
    never need pairing by eye; the rule's change is −1, from legal to illegal.
    """
    f = csv("target_flips.csv")
    names = gen2(f.checkpoint)
    flips = f.groupby("flip").targets.max().sort_values(ascending=False)
    callouts = {"to the opponent": (Callout("e64 (earlier inputs)", 12, 8),),
                "loses land": (Callout("e64", 12, 8),)}
    rows = []
    for flip, n in flips.items():
        d = by_checkpoint(f[f.flip == flip])
        few = n < FEW
        change = d.predicted_legal_after - d.predicted_legal_before
        median = change[present(names, change.index)].median()

        def median_bar(ax, y, median=median, few=few):
            ax.plot([median, median], [y - 0.4, y + 0.4], color="#bdbdbd", lw=5, zorder=1,
                    solid_capstyle="butt", alpha=0.45 if few else 1)

        rows.append(StripRow(f"{flip}\n{n:,} targets" + ("  (too few to weigh)" if few else ""),
                             change, band_colour=None, alpha=0.35 if few else 1.0,
                             callouts=callouts.get(flip, ()),
                             tick_colour=INK_SOFT if few else INK, extra=median_bar))
    panel = StripPanel(rows, names, refs=((-1, "the rule:\nlegal to illegal"), (0, "no change")),
                       xlim=(-1.08, 0.22), top=-0.15)
    strip_chart(panel, StripChart(
        "target-flips", (10.2, 4.8),
        "change in the target's mean predicted legality, after the flip − before; "
        "grey bar = the median; faint = too few to weigh",
        "Breaking the one condition a target restriction states: by the rule the "
        "target turns illegal", title_pad=22))


PIP_CONFIGURATIONS = ["surplus", "one short", "pip missing", "pip missing, +2",
                      "all off colour"]


#: Each row is named as the probes record's table names it, then described.
PIP_LABELS = {
    "surplus": "surplus: exact + 2 off-colour lands",
    "one short": "one short: exact less one land",
    "pip missing": "pip missing: same count, one\ncoloured pip's land off-colour",
    "pip missing, +2": "pip missing, +2: pip missing\n+ 2 off-colour lands",
    "all off colour": "all off colour: same count,\nevery land off-colour",
}


def colour_pips() -> None:
    """Change in the affordable verdict from the exact lands, and the two rankings."""
    c = csv("colour_pips.csv")
    r = csv("colour_pips_ranking.csv")
    names = gen2(c.checkpoint)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.0),
                                      gridspec_kw={"width_ratios": [1.5, 1]})
    configuration_rows = []
    for name in PIP_CONFIGURATIONS:
        d = c[c.configuration == name]
        affordable = not d.empty and bool(d.rule_affordable.iloc[0] >= 0.5)
        configuration_rows.append(StripRow(
            PIP_LABELS[name] + ("\nrule: affordable" if affordable else "\nrule: not affordable"),
            -d.set_index("checkpoint").below_exact_mean, band_half=0.44))
    draw_strip_panel(left, StripPanel(configuration_rows, names, refs=((0, "the exact lands"),),
                                      top=0.05, tick_style=dict(fontsize=8.5)))
    left.set_xlabel("predicted affordable, minus the exact lands' prediction,\nmean over "
                    "300 decisions")
    left.set_title("Change from the exact lands")
    groups = [("every configuration", "every\nconfiguration"),
              ("colours only", "exact, surplus against\nthe three off-colour rows"),
              ("amount only", "exact against\none short")]
    ranking_rows = [StripRow(label, by_checkpoint(r[r["items"].str.startswith(prefix)]).auc)
                    for prefix, label in groups]
    draw_strip_panel(right, StripPanel(ranking_rows, names, refs=((0.5, "chance"),),
                                       xlim=(0.4, 1.0), top=0.05, tick_style=dict(fontsize=8.5)))
    right.set_xlabel("AUC: affordable ranked above unaffordable\n(0.5 = chance)")
    right.set_title("Ranking by amount and by colour")
    fig.legend(handles=checkpoint_handles(names), loc="lower center", ncol=12,
               bbox_to_anchor=(0.5, -0.1), fontsize=8, columnspacing=1.0)
    fig.suptitle("Does the model check the colour of the mana, or only the amount? One marker "
                 "per checkpoint", x=0.01, ha="left", y=1.0)
    save(fig, "colour-pips")
