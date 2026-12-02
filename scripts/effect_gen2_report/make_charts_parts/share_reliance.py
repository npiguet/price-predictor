"""The share e carries against how much the trunk relies on it, per board question.

Its figures are drawn for the knowledge-probes record; their titles state that record's
findings.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from chart_style import save
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import gen2
from make_charts_parts.data import csv
from make_charts_parts.ladder import ladder_table, share_not_read
from make_charts_parts.style import INK, INK_SOFT, SLATE, LabelOffsets

#: Board question of the ladder, the output field the [ACT]-slot ablation reads for it,
#: its label and its colour. The affordable verdict and trigger firing are verdict bits
#: with no ablation field; may block has no share.
SHARE_RELIANCE = [("pt_until_end_of_turn", "pt_duration", "pump lasts until end of turn\n"
                   "(pt_duration)", "#4b2a86"),
                  ("affected", "gate", "card affected\n(the affected gate)", "#b8336a"),
                  ("dies", "zone_outcome", "dies\n(zone outcome)", "#8c7a5b"),
                  ("damage_taken", "damage_taken", "damage taken\n(damage_taken)", SLATE)]


def reliance_table(names: list[str]) -> pd.DataFrame:
    """Per checkpoint and field, the loss increase when matched noise replaces e at the
    ``[ACT]`` slot alone, divided by the field's own loss."""
    a = csv("ablation.csv")
    a = a[(a.replacement == "noise") & (a.scope == "act") & a.checkpoint.isin(names)]
    a = a.assign(reliance=a.loss_increase / a.base_loss)
    return a.pivot_table(index="checkpoint", columns="field", values="reliance")


@dataclass(frozen=True)
class Question:
    """One board question's points: a share and a reliance per checkpoint."""

    spec: tuple  # a row of SHARE_RELIANCE
    share: pd.Series
    reliance: pd.Series
    read: bool  # whether its median share is read


def draw_question(ax, question: Question, label_offsets: LabelOffsets) -> None:
    """One question's checkpoints faint, their median large (hollow when the share is not
    read) and labelled with its share and reliance."""
    target, _, label, colour = question.spec
    share, r, read = question.share, question.reliance, question.read
    ax.plot(share, r, "o", ms=4.2, color=colour, alpha=0.45, mec="none", zorder=3)
    mx, my = share.median(), r.median()
    ax.plot(mx, my, "o", ms=14, mec=colour, mew=2.2, color=colour if read else "white",
            zorder=5)
    dx, dy, ha = label_offsets.get(target, (14, 0, "left"))
    ax.annotate(f"{label}\nshare {mx:.2f}, +{my:.0%}", (mx, my), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.2, va="center", ha=ha, color=INK,
                zorder=6, arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.6,
                                          shrinkA=2, shrinkB=9))


def frame_share_axes(ax) -> None:
    """The log reliance scale, the share's two reference lines and the axis labels."""
    ax.set_yscale("log")
    ticks = [0.25, 0.5, 1, 2, 4, 8]
    ax.set_yticks(ticks, [f"+{t:.0%}" for t in ticks])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.25, 9)
    ax.set_xlim(-0.05, 1.45)
    for x in (0, 1):
        ax.axvline(x, color="black", lw=0.9, zorder=1)
    ax.text(0.0, 9.3, "board alone", ha="center", va="bottom", fontsize=8)
    ax.text(1.0, 9.3, "the model's answer", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("share carried by e: (rung 1 − rung 0) / (rung 3 − rung 0), MLP probes, "
                  "card-disjoint records")
    ax.set_ylabel("reliance: loss increase when matched noise replaces e at the [ACT] slot\n"
                  "alone, as a share of the field's own loss (log scale)")


def corner_notes(ax) -> None:
    """What each corner of the chart means."""
    corner = dict(fontsize=7.8, color=INK_SOFT, style="italic", linespacing=1.3)
    ax.text(0.02, 7.6, "low share, high reliance: the trunk does work e could carry;\n"
            "the probes record's rule moves it into e", va="top", **corner)
    ax.text(1.43, 0.28, "low reliance: the field leans little\non the acting ability's e",
            ha="right", va="bottom", **corner)
    ax.text(1.43, 7.6, "high share, high reliance:\ne carries it and the trunk reads it",
            ha="right", va="top", **corner)


def share_legend(fig) -> None:
    """The three marks, and the questions left out, below the chart."""
    handles = [Line2D([], [], marker="o", ls="none", ms=11, color=INK_SOFT, mec=INK_SOFT,
                      label="median over the checkpoints, share interpreted"),
               Line2D([], [], marker="o", ls="none", ms=11, color="white", mec=INK_SOFT,
                      mew=2, label="median, share not interpreted: the oracle rung closes "
                                   "under half the gap,\nso the rule asks for a stronger "
                                   "probe first"),
               Line2D([], [], marker="o", ls="none", ms=4.5, color=INK_SOFT, alpha=0.5,
                      label="one checkpoint")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.1), ncol=2,
               fontsize=8)
    fig.text(0.06, -0.135, "Not drawn: may block, whose share is undefined because the model "
             "scores no better than the board alone; the affordable verdict and trigger "
             "firing, which have no ablation field;\nthe two legal-target questions, which read "
             "the affected gate, so their reliance is card affected's.", fontsize=7.8,
             color=INK_SOFT)


def draw_share_vs_reliance(label_offsets: LabelOffsets) -> None:
    """Median share carried by e against the loss the trunk loses without the acting e.

    Share: the probes record's (rung 1 − rung 0) / (rung 3 − rung 0), MLP probes,
    card-disjoint records. Reliance: the loss increase when matched noise replaces e at
    the ``[ACT]`` slot alone, divided by the field's own loss. Both over the gen-2
    checkpoints trained with lethality copies, a run whose last epoch is its kept one
    counted once. ``label_offsets`` places each median's label by hand, ``(dx, dy, ha)``
    in points keyed by board question.
    """
    t = ladder_table()
    names = gen2(t.index.get_level_values("checkpoint"))
    rel = reliance_table(names)
    med = t.groupby("target").median()
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    for spec in SHARE_RELIANCE:
        target, field = spec[0], spec[1]
        draw_question(ax, Question(spec, t.loc[target, "share"].reindex(names),
                                   rel[field].reindex(names), not share_not_read(med.loc[target])),
                      label_offsets)
    frame_share_axes(ax)
    corner_notes(ax)
    share_legend(fig)
    ax.set_title("Of the questions drawn, only pump duration has a share the probes record's "
                 "rule can read: e carries\nthe answer and the trunk relies on it; deaths and "
                 "affected cards need a stronger probe first "
                 f"({len(names)} gen-2 checkpoints)", pad=22)
    save(fig, "share-vs-reliance")
