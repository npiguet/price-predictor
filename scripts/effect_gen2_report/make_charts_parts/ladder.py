"""Where knowledge lives: the probe ladder, rung by rung, and the share e carries.

Its figures are drawn for the knowledge-probes record; their titles state that record's
findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field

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
from make_charts_parts.strips import StripRow, band, strip, top_down
from make_charts_parts.style import INK_SOFT, PURPLE, PURPLE_SOFT, SLATE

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


def share_not_read(medians: pd.Series) -> bool:
    """Whether a target's median share is left unread: under 0.9 while the oracle rung
    closes less than ``ORACLE_FLOOR`` of the gap."""
    return medians["share_o"] < ORACLE_FLOOR and medians["share"] < 0.9


@dataclass
class Ladder:
    """The ladder table, its medians per target and which targets have a share to read."""

    t: pd.DataFrame
    names: list[str]
    med: pd.DataFrame = dataclass_field(init=False)
    defined: pd.Series = dataclass_field(init=False)
    flagged: set = dataclass_field(init=False)

    def __post_init__(self) -> None:
        self.med = self.t.groupby("target").median()
        # The share is defined only where the model's answer beats the board alone.
        self.defined = self.med["3"] > self.med["0"]
        self.med.loc[~self.defined, ["share", "share_w", "share_o"]] = np.nan
        self.flagged = {x for x in self.med.index
                        if self.defined[x] and share_not_read(self.med.loc[x])}

    def auc_targets(self) -> list[str]:
        """The AUC targets, highest median share first."""
        auc = [x for x in LADDER_TARGETS if x in self.med.index and x != "damage_taken"]
        return sorted(auc, key=lambda x: -np.nan_to_num(self.med.loc[x, "share"], nan=-9))


def draw_rungs(ax, y: float, d: pd.DataFrame) -> None:
    """Each rung's range over the checkpoints as a line and its median as its mark."""
    for k, (rung, _, style) in enumerate(RUNGS):
        yy = y + (2.5 - k) * 0.13
        ax.plot([d[rung].min(), d[rung].max()], [yy, yy], color=style["mec"], lw=1.4,
                alpha=0.55, zorder=2, solid_capstyle="butt")
        ax.plot(d[rung].median(), yy, ls="none", ms=RUNG_MS[rung], mew=0.3, zorder=3, **style)


def draw_oracle_ticks(sax, y: float, medians: pd.Series) -> None:
    """The shares rungs 1w and 1o close: a tick across the row named by its rung, 1w named
    above the row and 1o below it so that close ticks stay legible."""
    for col, rung, end in (("share_w", "1w", 0.33), ("share_o", "1o", -0.33)):
        colour = RUNGS_BY_NAME[rung]["mec"]
        v = medians[col]
        x = np.clip(v, -0.37, 1.22)
        sax.plot([x, x], [y - 0.33, y + 0.33], color=colour, lw=1.6, alpha=0.8,
                 ls="-" if rung == "1w" else (0, (2, 1.2)), zorder=1.5)
        sax.text(x, y + end, rung if v >= -0.37 else f"{rung} at {v:.2f}",
                 ha="center" if v >= -0.37 else "left", fontsize=7.2,
                 va="bottom" if end > 0 else "top", color=colour, fontweight="bold")


def draw_share_row(sax, y: float, target: str, lad: Ladder) -> None:
    """One target's shares, one marker per checkpoint, or why it has none."""
    if not lad.defined[target]:
        sax.text(0.42, y, "no share: the model scores no better than the board alone",
                 ha="center", va="center", fontsize=8, color=INK_SOFT, style="italic")
        return
    share = lad.t.loc[target]["share"]
    strip(sax, y, StripRow("", share.clip(-0.4, 1.25), ms=6), lad.names)
    draw_oracle_ticks(sax, y, lad.med.loc[target])
    closes = lad.med.loc[target, "share_o"]
    closes = f"{closes:.0%}" if closes > 0 else "none"
    note = (f"oracle rung closes {closes} of the gap:\n"
            "share not interpreted" if target in lad.flagged else "")
    sax.text(1.24, y - 0.44, note, ha="right", va="bottom", fontsize=7.2, color="#8a6a00",
             style="italic")


def frame_ladder_group(ax, sax, targets: list[str]) -> None:
    """The rows' labels and limits of one group, shared by its rung and share panels."""
    ax.set_yticks(range(len(targets)), [LADDER_TARGETS[x] for x in targets][::-1])
    ax.set_ylim(-0.55, len(targets) - 0.45)
    sax.set_ylim(*ax.get_ylim())
    sax.set_yticks(range(len(targets)), [""] * len(targets))
    for a in (ax, sax):
        a.grid(axis="y", visible=False)
    sax.set_xlim(-0.4, 1.26)
    for x in (0, 1):
        sax.axvline(x, color="black", lw=0.9, zorder=1)


def draw_ladder_group(ax, sax, targets: list[str], lad: Ladder) -> None:
    """One group of targets: the rungs on ``ax``, the shares on ``sax``, flagged rows shaded."""
    for y, target in top_down(targets):
        if target in lad.flagged:
            for a in (ax, sax):
                band(a, y, "#fbf3dc", 0.47)
        draw_rungs(ax, y, lad.t.loc[target])
        draw_share_row(sax, y, target, lad)
    frame_ladder_group(ax, sax, targets)


def label_ladder_axes(rung_ax: list, share_ax: list, n_auc: int) -> None:
    """The scales, reference lines and titles of the four panels."""
    rung_ax[0].set_xlim(0.5, 1.005)
    rung_ax[0].axvline(0.5, color="black", lw=1.5)
    rung_ax[0].text(0.503, -0.5, "chance", fontsize=8, color=INK_SOFT, va="bottom")
    rung_ax[0].set_xlabel("AUC")
    rung_ax[1].set_xlim(-0.3, 0.8)
    rung_ax[1].axvline(0, color="black", lw=0.9)
    rung_ax[1].set_xlabel("R² (0 = the target's mean)")
    share_ax[0].set_xticklabels([])
    share_ax[0].text(0.0, n_auc - 0.5, "board alone", ha="center", va="bottom", fontsize=8)
    share_ax[0].text(1.0, n_auc - 0.5, "the model's answer", ha="center", va="bottom",
                     fontsize=8)
    share_ax[1].set_xlabel("share carried by e: (rung 1 − rung 0) / (rung 3 − rung 0)")
    rung_ax[0].set_title("(a) Each rung: median over the checkpoints, line = range", pad=18)
    share_ax[0].set_title("(b) The share e carries, one marker per checkpoint", pad=18)


def ladder_legends(fig, names: list[str]) -> None:
    """The rung marks and tick styles, then the checkpoint markers, below the panels."""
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


def ladder() -> None:
    """(a) every rung per target; (b) the share e carries, rows sorted by its median."""
    t = ladder_table()
    lad = Ladder(t, gen2(t.index.get_level_values("checkpoint")))
    auc = lad.auc_targets()
    fig = plt.figure(figsize=(13.2, 9.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[len(auc), 1.25], width_ratios=[1, 1.05],
                            hspace=0.2, wspace=0.09)
    rung_ax = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])]
    share_ax = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    draw_ladder_group(rung_ax[0], share_ax[0], auc, lad)
    draw_ladder_group(rung_ax[1], share_ax[1], ["damage_taken"], lad)
    label_ladder_axes(rung_ax, share_ax, len(auc))
    ladder_legends(fig, lad.names)
    fig.suptitle("Where the knowledge lives, card-disjoint records, the "
                 f"{len(lad.names)} gen-2 checkpoints trained with lethality copies", x=0.01,
                 ha="left", y=0.95)
    save(fig, "probe-ladder")
