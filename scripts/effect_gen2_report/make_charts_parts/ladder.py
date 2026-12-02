"""Where knowledge lives: the probe ladder and the share e carries against the trunk's
reliance on it."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _lib.style import GRAY
from chart_style import save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from make_charts_parts.checkpoints import gen2
from make_charts_parts.data import csv
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.strips import band, strip
from make_charts_parts.style import INK, INK_SOFT, PURPLE, PURPLE_SOFT, SLATE, LabelOffsets

LADDER_TARGETS = {"affordable": "affordable", "pt_until_end_of_turn": "pump lasts until EOT",
                  "legal_target": "legal target",
                  "legal_target_protected": "legal target, protected",
                  "fires": "trigger fires", "affected": "card affected", "dies": "dies",
                  "may_block": "may block", "damage_taken": "damage taken"}


#: The rungs, bottom to top of the model, with each one's mark.
#: Each rung is drawn as its own name, so that no rung borrows a checkpoint's stage shape.
RUNGS = [("0", "rung 0: board alone", dict(marker=r"$\mathsf{0}$", color=GRAY, mec=GRAY)),
         ("1w", "rung 1w: board + random vector of e's width",
          dict(marker=r"$\mathsf{1w}$", color=GRAY, mec=GRAY)),
         ("1", "rung 1: board + e", dict(marker=r"$\mathsf{1}$", color=PURPLE, mec=PURPLE)),
         ("1o", "rung 1o: board + the true values (oracle)",
          dict(marker=r"$\mathsf{1o}$", color=PURPLE_SOFT, mec=PURPLE)),
         ("2", "rung 2: probe on the trunk's vector",
          dict(marker=r"$\mathsf{2}$", color=SLATE, mec=SLATE)),
         ("3", "rung 3: the model's own answer",
          dict(marker=r"$\mathsf{3}$", color="black", mec="black"))]


#: A text marker needs more room than a shape to read: two-character names wider still.
RUNG_MS = {"0": 8, "1": 8, "2": 8, "3": 10, "1w": 13, "1o": 13}

RUNGS_BY_NAME = {rung: style for rung, _, style in RUNGS}

#: A share is read only where the oracle rung closes at least this much of the gap.
ORACLE_FLOOR = 0.5


def ladder_table() -> pd.DataFrame:
    """Card-disjoint rungs per target and checkpoint, with the shares the record defines.

    MLP probes for rungs 0 to 2, the model's own head for rung 3; the gen-2 checkpoints
    trained with lethality copies, a run whose last epoch is its kept one counted once.
    ``share`` is (1 − 0)/(3 − 0); ``share_w`` and ``share_o`` put rungs 1w and 1o in the
    numerator.
    """
    lad = csv("probe_ladder.csv")
    lad = lad[(lad.stratum == "card-disjoint")
              & (((lad.probe == "mlp") & lad.rung.isin(["0", "1", "1w", "1o", "2"]))
                 | ((lad.probe == "model") & (lad.rung == "3")))]
    lad = lad[lad.checkpoint.isin(gen2(lad.checkpoint, copies_only=True))]
    t = lad.pivot_table(index=["target", "checkpoint"], columns="rung", values="score")
    gap = t["3"] - t["0"]
    for col, rung in (("share", "1"), ("share_w", "1w"), ("share_o", "1o")):
        t[col] = (t[rung] - t["0"]) / gap
    t.loc[gap <= 0, ["share", "share_w", "share_o"]] = np.nan
    return t


def ladder() -> None:
    """(a) every rung per target; (b) the share e carries, rows sorted by its median."""
    t = ladder_table()
    names = gen2(t.index.get_level_values("checkpoint"))
    med = t.groupby("target").median()
    # The share is defined only where the model's answer beats the board alone.
    defined = med["3"] > med["0"]
    med.loc[~defined, ["share", "share_w", "share_o"]] = np.nan
    auc = [x for x in LADDER_TARGETS if x in med.index and x != "damage_taken"]
    auc = sorted(auc, key=lambda x: -np.nan_to_num(med.loc[x, "share"], nan=-9))
    flagged = {x for x in med.index if defined[x] and med.loc[x, "share_o"] < ORACLE_FLOOR
               and med.loc[x, "share"] < 0.9}
    fig = plt.figure(figsize=(13.2, 9.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[len(auc), 1.25], width_ratios=[1, 1.05],
                            hspace=0.2, wspace=0.09)
    rung_ax = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    share_ax = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    groups = [(auc, rung_ax[0], share_ax[0]), (["damage_taken"], rung_ax[1], share_ax[1])]
    step = 0.13
    for targets, ax, sax in groups:
        for i, target in enumerate(targets):
            y = len(targets) - 1 - i
            if target in flagged:
                for a in (ax, sax):
                    band(a, y, "#fbf3dc", 0.47)
            d = t.loc[target]
            for k, (rung, _, style) in enumerate(RUNGS):
                yy = y + (2.5 - k) * step
                ax.plot([d[rung].min(), d[rung].max()], [yy, yy], color=style["mec"], lw=1.4,
                        alpha=0.55, zorder=2, solid_capstyle="butt")
                ax.plot(d[rung].median(), yy, ls="none", ms=RUNG_MS[rung], mew=0.3, zorder=3,
                        **style)
            share = d["share"]
            if defined[target]:
                strip(sax, y, share.clip(-0.4, 1.25), names, spread=0.3, ms=6)
                # The shares rungs 1w and 1o close: a tick across the row named by its rung,
                # 1w named above the row and 1o below it so that close ticks stay legible.
                for col, rung, end in (("share_w", "1w", 0.33), ("share_o", "1o", -0.33)):
                    colour = RUNGS_BY_NAME[rung]["mec"]
                    v = med.loc[target, col]
                    x = np.clip(v, -0.37, 1.22)
                    sax.plot([x, x], [y - 0.33, y + 0.33], color=colour, lw=1.6, alpha=0.8,
                             ls="-" if rung == "1w" else (0, (2, 1.2)), zorder=1.5)
                    sax.text(x, y + end, rung if v >= -0.37 else f"{rung} at {v:.2f}",
                             ha="center" if v >= -0.37 else "left", fontsize=7.2,
                             va="bottom" if end > 0 else "top", color=colour,
                             fontweight="bold")
                closes = med.loc[target, "share_o"]
                closes = f"{closes:.0%}" if closes > 0 else "none"
                note = (f"oracle rung closes {closes} of the gap:\n"
                        "share not interpreted" if target in flagged else "")
                sax.text(1.24, y - 0.44, note, ha="right", va="bottom", fontsize=7.2,
                         color="#8a6a00", style="italic")
            else:
                sax.text(0.42, y, "no share: the model scores no better than the board alone",
                         ha="center", va="center", fontsize=8, color=INK_SOFT, style="italic")
        ax.set_yticks(range(len(targets)), [LADDER_TARGETS[x] for x in targets][::-1])
        ax.set_ylim(-0.55, len(targets) - 0.45)
        sax.set_ylim(*ax.get_ylim())
        sax.set_yticks(range(len(targets)), [""] * len(targets))
        for a in (ax, sax):
            a.grid(axis="y", visible=False)
        sax.set_xlim(-0.4, 1.26)
        for x in (0, 1):
            sax.axvline(x, color="black", lw=0.9, zorder=1)
    rung_ax[0].set_xlim(0.5, 1.005)
    rung_ax[0].axvline(0.5, color="black", lw=1.5)
    rung_ax[0].text(0.503, -0.5, "chance", fontsize=8, color=INK_SOFT, va="bottom")
    rung_ax[0].set_xlabel("AUC")
    rung_ax[1].set_xlim(-0.3, 0.8)
    rung_ax[1].axvline(0, color="black", lw=0.9)
    rung_ax[1].set_xlabel("R² (0 = the target's mean)")
    share_ax[0].set_xticklabels([])
    share_ax[0].text(0.0, len(auc) - 0.5, "board alone", ha="center", va="bottom", fontsize=8)
    share_ax[0].text(1.0, len(auc) - 0.5, "the model's answer", ha="center", va="bottom",
                     fontsize=8)
    share_ax[1].set_xlabel("share carried by e: (rung 1 − rung 0) / (rung 3 − rung 0)")
    rung_ax[0].set_title("(a) Each rung: median over the checkpoints, line = range", pad=18)
    share_ax[0].set_title("(b) The share e carries, one marker per checkpoint", pad=18)
    handles = [Line2D([], [], ls="none", ms=RUNG_MS[r], mew=0.3, label=lab, **style)
               for r, lab, style in RUNGS]
    handles += [Line2D([], [], color=GRAY, lw=1.6,
                       label="(b) 1w: the share rung 1w closes, median"),
                Line2D([], [], color=PURPLE, lw=1.6, ls=(0, (2, 1.2)),
                       label="(b) 1o: the share rung 1o closes, median"),
                Patch(color="#fbf3dc", label=f"share under 0.9 and the oracle closes under "
                                             f"{ORACLE_FLOOR:.0%} of the gap: share not read")]
    fig.legend(handles=handles, loc="lower left", ncol=3, bbox_to_anchor=(0.03, -0.045),
               fontsize=8)
    fig.legend(handles=checkpoint_handles(names), loc="lower left", ncol=6,
               bbox_to_anchor=(0.03, -0.085), fontsize=8)
    fig.suptitle("Where the knowledge lives, card-disjoint records, the "
                 f"{len(names)} gen-2 checkpoints trained with lethality copies", x=0.01,
                 ha="left", y=0.95)
    save(fig, "probe-ladder")


#: Board question of the ladder, the output field the [ACT]-slot ablation reads for it,
#: its label and its colour. The affordable verdict and trigger firing are verdict bits
#: with no ablation field; may block has no share.
SHARE_RELIANCE = [("pt_until_end_of_turn", "pt_duration", "pump lasts until end of turn\n"
                   "(pt_duration)", "#4b2a86"),
                  ("affected", "gate", "card affected\n(the affected gate)", "#b8336a"),
                  ("dies", "zone_outcome", "dies\n(zone outcome)", "#8c7a5b"),
                  ("damage_taken", "damage_taken", "damage taken\n(damage_taken)", SLATE)]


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
    a = csv("ablation.csv")
    a = a[(a.replacement == "noise") & (a.scope == "act") & a.checkpoint.isin(names)]
    a = a.assign(reliance=a.loss_increase / a.base_loss)
    rel = a.pivot_table(index="checkpoint", columns="field", values="reliance")
    med = t.groupby("target").median()
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    for target, field, label, colour in SHARE_RELIANCE:
        share = t.loc[target, "share"].reindex(names)
        r = rel[field].reindex(names)
        read = not (med.loc[target, "share_o"] < ORACLE_FLOOR and med.loc[target, "share"] < 0.9)
        ax.plot(share, r, "o", ms=4.2, color=colour, alpha=0.45, mec="none", zorder=3)
        mx, my = share.median(), r.median()
        ax.plot(mx, my, "o", ms=14, mec=colour, mew=2.2, color=colour if read else "white",
                zorder=5)
        dx, dy, ha = label_offsets.get(target, (14, 0, "left"))
        ax.annotate(f"{label}\nshare {mx:.2f}, +{my:.0%}", (mx, my), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.2, va="center", ha=ha, color=INK,
                    zorder=6, arrowprops=dict(arrowstyle="-", color=INK_SOFT, lw=0.6,
                                                  shrinkA=2, shrinkB=9))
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
    corner = dict(fontsize=7.8, color=INK_SOFT, style="italic", linespacing=1.3)
    ax.text(0.02, 7.6, "low share, high reliance: the trunk does work e could carry;\n"
            "the probes record's rule moves it into e", va="top", **corner)
    ax.text(1.43, 0.28, "low reliance: the field leans little\non the acting ability's e",
            ha="right", va="bottom", **corner)
    ax.text(1.43, 7.6, "high share, high reliance:\ne carries it and the trunk reads it",
            ha="right", va="top", **corner)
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
    ax.set_title("Of the questions drawn, only pump duration has a share the probes record's "
                 "rule can read: e carries\nthe answer and the trunk relies on it; deaths and "
                 "affected cards need a stronger probe first "
                 f"({len(names)} gen-2 checkpoints)", pad=22)
    save(fig, "share-vs-reliance")
