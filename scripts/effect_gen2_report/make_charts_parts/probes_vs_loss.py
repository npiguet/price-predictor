"""The probes against the validation losses: each checkpoint's probe mean against each loss,
an arrow per continuation run.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from chart_style import WIDTH_COLOUR, save
from lineage import RUN_LIST, WIDTH_OF

from make_charts_parts.checkpoints import checkpoint_marker, gen2, run_colour, stage_of
from make_charts_parts.data import csv, probe_mean
from make_charts_parts.legend import checkpoint_handles
from make_charts_parts.style import INK_SOFT, LabelOffsets


@dataclass(frozen=True)
class ProbePanel:
    """One panel: the checkpoints' losses and probe means, those drawn, the panel's loss
    and the hand-placed label offsets."""

    ck: pd.DataFrame
    names: list[str]
    loss: str
    label_offsets: LabelOffsets

    def offset(self, name: str, default: tuple) -> tuple:
        return self.label_offsets.get((self.loss, name), default)


def draw_run_arrow(ax, panel: ProbePanel, run: str) -> None:
    """An arrow from the run's lowest card-disjoint epoch to its last, named at its middle."""
    b, la = panel.ck.loc[f"{run} best"], panel.ck.loc[f"{run} last"]
    loss = panel.loss
    ax.annotate("", (la[loss], la.probe), (b[loss], b.probe),
                arrowprops=dict(arrowstyle="-|>", color=run_colour(run), lw=1.4,
                                shrinkA=5, shrinkB=5, mutation_scale=11))
    mid = ((b[loss] + la[loss]) / 2, (b.probe + la.probe) / 2)
    dx, dy, ha = panel.offset(run, (0, 7, "center"))
    ax.annotate(run, mid, xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                ha=ha, va="center", fontweight="bold", color=WIDTH_COLOUR[WIDTH_OF[run]])


def draw_probe_point(ax, panel: ProbePanel, name: str) -> None:
    """One checkpoint's marker; an arm's named beside it, and A256's merged kept epoch."""
    r = panel.ck.loc[name]
    xy = (r[panel.loss], r.probe)
    ax.plot(*xy, zorder=4, **checkpoint_marker(name, 7.5))
    if stage_of(name) in ("arm", "none"):
        dx, dy, ha = panel.offset(name, (8, 0, "left"))
        ax.annotate(name, xy, xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    color=INK_SOFT, ha=ha, va="center")
    elif name == "A256 best":
        dx, dy, ha = panel.offset(name, (0, -11, "center"))
        ax.annotate("A256 best = last", xy, xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, ha=ha, va="center", color=WIDTH_COLOUR[256],
                    fontweight="bold")


def draw_probe_panel(ax, panel: ProbePanel, label: str) -> None:
    """Every run's arrow, then every checkpoint's marker, against one loss."""
    for run in (r.name for r in RUN_LIST if r.parent):
        if f"{run} best" in panel.names and f"{run} last" in panel.names:
            draw_run_arrow(ax, panel, run)
    for name in panel.names:
        draw_probe_point(ax, panel, name)
    ax.set_xlabel(f"{label} (lower is better, to the left)")
    ax.set_title(f"against the {label}")


def draw_probes_vs_loss(label_offsets: LabelOffsets) -> None:
    """Each checkpoint's probe mean against each validation loss, an arrow per run from
    its lowest card-disjoint epoch to its last.

    ``label_offsets`` places a label by hand, ``(dx, dy, ha)`` in points keyed by
    ``(panel's loss, checkpoint or run)``: the record's own corners crowd.
    """
    ck = csv("checkpoints.csv").set_index("checkpoint")
    ck["probe"] = probe_mean()
    # A checkpoint whose probes have not run yet has no point to draw.
    names = gen2(ck.dropna(subset=["probe"]).index)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharey=True)
    for ax, (loss, label) in zip(axes, (("card_disjoint", "card-disjoint loss"),
                                        ("game_disjoint", "game-disjoint loss"))):
        draw_probe_panel(ax, ProbePanel(ck, names, loss, label_offsets), label)
    axes[0].set_ylabel("mean of the model's own probe scores\n(AUC, game-disjoint records; "
                       "higher is better)")
    axes[0].legend(handles=checkpoint_handles(names), fontsize=7.5, loc="lower left", ncol=2)
    fig.suptitle("Probes against each validation loss: each arrow goes from a run's lowest "
                 "card-disjoint epoch to its last", x=0.01, ha="left", y=0.96)
    save(fig, "probes-vs-loss")
