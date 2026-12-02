"""The training charts: losses by epoch, their swing, the probes against the losses and the
explained deviance by field."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save, shade
from lineage import LINES, NO_COPIES, RUN_LIST, WIDTH_OF, WIDTHS
from matplotlib.lines import Line2D

from make_charts_parts.checkpoints import (
    NO_COPY_RUNS,
    checkpoint_marker,
    gen2,
    run_colour,
    stage_of,
)
from make_charts_parts.data import csv, loss_noise_table, probe_mean
from make_charts_parts.legend import checkpoint_handles, stage_handles
from make_charts_parts.style import (
    INK_SOFT,
    STAGE_CURVE,
    STAGE_CURVE_SHADE,
    STAGE_MARKER,
    STAGE_NAME,
    LabelOffsets,
)


def training_losses() -> None:
    ep = csv("epochs.csv")
    widths = [w for w in WIDTHS if LINES[w][0] in set(ep.run)]
    metrics = ("card_disjoint", "game_disjoint", "train")
    fig, axes = plt.subplots(len(metrics), len(widths), figsize=(4.3 * len(widths), 9.4),
                             sharey="row", sharex=True, squeeze=False)
    limits = {"card_disjoint": (3.4, 4.6), "game_disjoint": (2.75, 3.7), "train": (2.6, 4.7)}
    last_epoch = int(ep[ep.run != "gen-1"].epoch.max())
    for col, width in enumerate(widths):
        for row, metric in enumerate(metrics):
            ax = axes[row][col]
            no_copies = NO_COPIES.get(width)
            if no_copies in set(ep.run):
                d = ep[ep.run == no_copies]
                ax.plot(d.epoch, d[metric], color=STAGE_CURVE["none"], lw=1.3)
            for run in LINES[width]:
                d = ep[ep.run == run].sort_values("epoch")
                if d.empty:
                    continue
                stage = stage_of(run)
                ax.plot(d.epoch, d[metric], color=STAGE_CURVE[stage], lw=1.3)
                best = d.loc[d.card_disjoint.idxmin()]
                ax.plot(best.epoch, best[metric], STAGE_MARKER[stage], ms=9,
                        color=STAGE_CURVE[stage], mec="white", mew=1.0, zorder=5)
            ax.set_ylim(*limits[metric])
            ax.set_xlim(5, last_epoch + 1)
            if row == 0:
                done = LINES[width][0] in set(csv("checkpoints.csv").run)
                ax.set_title(f"{width}-wide e" + ("" if done else " (still training)"),
                             color=WIDTH_COLOUR[width])
            if col == 0:
                ax.set_ylabel({"train": "training loss"}.get(
                    metric, metric.replace("_", "-") + " loss"))
            if row == len(metrics) - 1:
                ax.set_xlabel("epoch")
    handles = [Line2D([], [], color=STAGE_CURVE["none"], lw=1.3, label="arm without copies")]
    handles += stage_handles(lambda s: dict(color=STAGE_CURVE[s], lw=1.3,
                                            marker=STAGE_MARKER[s], ms=7, mec="white"))
    handles += [Line2D([], [], ls="none", label="large marker: the run's lowest "
                       "card-disjoint epoch")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.025),
               fontsize=8.5)
    fig.suptitle("Validation and training losses by epoch; the large marker is each run's lowest "
                 "card-disjoint epoch (▲ arm, ■ A run, ● B run)", x=0.01, ha="left", y=0.95)
    fig.subplots_adjust(bottom=0.08)
    save(fig, "training-losses")


def loss_noise() -> None:
    """The swing per stage and width, with run A's swing over run B's written at each B."""
    sd = loss_noise_table()
    widths = [w for w in WIDTHS if all(r in sd.index for r in LINES[w])]
    bare = [r for r in NO_COPY_RUNS if r in sd.index]
    bare_x = [-1.1 + 0.25 * k for k in range(len(bare))]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
    for ax, (metric, label) in zip(axes, (("card_disjoint", "card-disjoint loss"),
                                          ("game_disjoint", "game-disjoint loss"),
                                          ("train", "training loss"))):
        for x, run in zip(bare_x, bare):
            ax.plot(x, sd.loc[run, metric], **checkpoint_marker(run, 6))
        order = sorted(widths, key=lambda w: -sd.loc[LINES[w][2], metric])
        for width in widths:
            runs = LINES[width]
            xs = np.arange(3) + (widths.index(width) - 1) * 0.06
            ys = [sd.loc[r, metric] for r in runs]
            ax.plot(xs, ys, color=WIDTH_COLOUR[width], lw=1.4, zorder=2)
            for x, y, run in zip(xs, ys, runs):
                ax.plot(x, y, **checkpoint_marker(run, 7))
            ratio = ys[1] / ys[2]
            dy = 7 * (1 - order.index(width)) if len(order) == 3 else 0
            ax.annotate(f"÷{ratio:.1f}", (xs[2], ys[2]), xytext=(9, dy), textcoords="offset points",
                        fontsize=8.5, color=WIDTH_COLOUR[width], va="center", fontweight="bold")
        ax.set_yscale("log")
        # The arms without copies are named one by one, since they share one grey.
        ax.set_xticks(bare_x + [0, 1, 2], bare + ["arm", "A run\nfull rate", "B run\na tenth"])
        for tick in ax.get_xticklabels()[:len(bare)]:
            tick.set(rotation=90, fontsize=7.5, color=INK_SOFT)
        ax.axvline(-0.35, color=GRAY, lw=0.6)
        ax.text(-0.75, 0.0105, "without\ncopies", ha="center", va="bottom", fontsize=7.5,
                color=INK_SOFT)
        ax.set_xlim(-1.3, 2.55)
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("standard deviation around the\nfive-epoch moving mean (log scale)")
    ticks = [0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15]
    axes[0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.legend(handles=checkpoint_handles(bare + [r for w in widths for r in LINES[w]],
                                          fill=False),
               loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.29), fontsize=8.5)
    fig.suptitle("Epoch-to-epoch swing of each loss, from epoch 10 on; ÷ is how many times "
                 "smaller the B run's swing is than the A run's.\nRuns B64, B128 and B256 train "
                 "at a tenth of the learning rate", x=0.01, ha="left", y=1.06)
    save(fig, "loss-noise")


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
        for run in (r.name for r in RUN_LIST if r.parent):
            best, last = f"{run} best", f"{run} last"
            if best in names and last in names:
                b, la = ck.loc[best], ck.loc[last]
                ax.annotate("", (la[loss], la.probe), (b[loss], b.probe),
                            arrowprops=dict(arrowstyle="-|>", color=run_colour(run), lw=1.4,
                                            shrinkA=5, shrinkB=5, mutation_scale=11))
                mid = ((b[loss] + la[loss]) / 2, (b.probe + la.probe) / 2)
                dx, dy, ha = label_offsets.get((loss, run), (0, 7, "center"))
                ax.annotate(run, mid, xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                            ha=ha, va="center", fontweight="bold",
                            color=WIDTH_COLOUR[WIDTH_OF[run]])
        for name in names:
            r = ck.loc[name]
            ax.plot(r[loss], r.probe, zorder=4, **checkpoint_marker(name, 7.5))
            if stage_of(name) in ("arm", "none"):
                dx, dy, ha = label_offsets.get((loss, name), (8, 0, "left"))
                ax.annotate(name, (r[loss], r.probe), xytext=(dx, dy),
                            textcoords="offset points", fontsize=7.5, color=INK_SOFT,
                            ha=ha, va="center")
            elif name == "A256 best":
                dx, dy, ha = label_offsets.get((loss, name), (0, -11, "center"))
                ax.annotate("A256 best = last", (r[loss], r.probe), xytext=(dx, dy),
                            textcoords="offset points", fontsize=7.5, ha=ha, va="center",
                            color=WIDTH_COLOUR[256], fontweight="bold")
        ax.set_xlabel(f"{label} (lower is better, to the left)")
        ax.set_title(f"against the {label}")
    axes[0].set_ylabel("mean of the model's own probe scores\n(AUC, game-disjoint records; "
                       "higher is better)")
    axes[0].legend(handles=checkpoint_handles(names), fontsize=7.5, loc="lower left", ncol=2)
    fig.suptitle("Probes against each validation loss: each arrow goes from a run's lowest "
                 "card-disjoint epoch to its last", x=0.01, ha="left", y=0.96)
    save(fig, "probes-vs-loss")


def field_explained() -> None:
    """Card-disjoint explained deviance per field and epoch, the runs with copies by width.

    The curves are too noisy to follow as dots and dashes, so every curve is solid at one
    thickness: the hue gives the width and the lightness the stage, light arm to dark B run.
    """
    fe = csv("fields_by_epoch.csv")
    fields = [("gate", "affected gate"), ("zone_outcome", "zone outcome"),
              ("keywords_gained", "keywords gained"), ("blocker_legal", "blocking legality"),
              ("types_gained", "types gained"), ("poison_delta", "poison")]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=True)
    widths = set()
    for ax, (field, label) in zip(axes.flat, fields):
        low = 0
        for width in WIDTHS:
            for run in LINES[width]:
                d = fe[(fe.run == run) & (fe.field == field)].sort_values("epoch")
                if not d.empty:
                    colour = shade(WIDTH_COLOUR[width], STAGE_CURVE_SHADE[stage_of(run)])
                    ax.plot(d.epoch, d.explained_pct, color=colour, lw=1.3)
                    low = min(low, d.explained_pct.min())
                    widths.add(width)
        ax.set_title(label)
        ax.axhline(0, color=INK_SOFT, lw=0.8)
        bottom = min(-40, 10 * np.floor(low / 10) - 5)
        ax.set_ylim(bottom, 100)
        if bottom < -40:
            ax.set_title(f"{label}  (scale to −{abs(bottom):.0f}, not −40)")
    axes[1][2].text(0.98, 0.04, "below 0: worse than\na constant prediction",
                    transform=axes[1][2].transAxes, ha="right", fontsize=7.5, color=INK_SOFT)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of the constant\nprediction's loss removed")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    handles = [Line2D([], [], color=shade(WIDTH_COLOUR[w], STAGE_CURVE_SHADE[s]), lw=1.3,
                      label=f"{w}-wide e, {STAGE_NAME[s]}")
               for w in sorted(widths) for s in ("arm", "A", "B")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12),
               fontsize=8.5)
    fig.suptitle("Card-disjoint explained deviance by field, the runs with lethality copies of "
                 "each width",
                 x=0.01, ha="left", y=0.96)
    save(fig, "fields-explained")
