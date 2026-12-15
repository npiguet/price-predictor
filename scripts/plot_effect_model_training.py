"""Chart the ability-effect model's training logs. Three charts, one script.

Reads the per-epoch summary lines that ``train-effect-model`` writes to each
run's ``train.log`` (a line like ``epoch 40 | train 4.0311 | card-disjoint
2.9648 | game-disjoint 2.6789 | affected F1 0.824 | zone acc 0.978 | deviance
0.014``, immediately followed by a ``  fields: ...`` line breaking the
card-disjoint loss down per output field) and renders:

  1  losses-by-stratum -- train / card-disjoint / game-disjoint loss per
     epoch, one small-multiple panel per model variant (full, identity,
     taxonomy, state-only), sharing a y-axis so the panels compare directly.
     The no-state run is left out: its loss sits near 9-10 throughout, and a
     shared axis stretched to fit it would flatten every other panel.
  2  per-field -- explained-% per epoch for the full model's largest-floor
     fields, one small-multiple panel per field (a shared panel would need
     ten colours, which the categorical palette does not have to give).
  3  per-field-paired -- explained-% at each run's own best epoch, full vs
     identity, same field set as (2), as paired bars.

"Explained %" is what the training log itself reports next to each field's
card-disjoint loss: ``1 - loss / floor``, where ``floor`` is a constant
(base-rate) predictor's loss on that field. 0% means the head does no better
than the base rate; negative means worse; the log prints ``n/a`` where the
field never varies in the validation sample, and those epochs are simply
absent from that field's line.

The sparse field group (keywords, counters, colors/types gained-or-lost,
control/attachment/duration changes) switches on at the first step of epoch
3 -- a curriculum boundary, not a regression -- so every chart marks it with
a dashed vertical line and every panel's loss is only comparable to another
epoch on the same side of it. Epoch-1 training loss (~15-16, an average over
the epoch's own warmup) dwarfs every later value; the loss charts clip the
y-axis to the range that matters and annotate the off-scale point instead of
letting it flatten the rest of the chart.

Colours are the blue/orange/green of ``_lib.style``, the palette every
experiment figure shares -- this script never puts more than three colours on
one panel.

The charts are the gen-1 effect-model record's
(``experiments/2026-09-04-ability-effect-model-design.md``, runs of
2026-09-17): ``TOP_FIELDS`` and the per-field note's "epoch 39" are that
record's full model at its best epoch.

Usage
-----
    python scripts/plot_effect_model_training.py \\
        --runs-dir models/effects/runs --prefix 2026-09-17 \\
        --out-dir experiments/images --name-prefix 2026-09-19-effect-model-
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from _lib.style import BG, BLUE, GREEN, INK, INK2, MUTED, ORANGE, RULE
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from effects.application.training_log import EpochSummary, parse_epoch_summaries

GRID = "#e1e0d9"

VARIANTS = (
    ("full-textless-corpus", "full model", BLUE),
    ("identity", "identity baseline", ORANGE),
    ("taxonomy", "taxonomy baseline", GREEN),
    ("state-only", "state-only baseline", MUTED),
)
STRATA = (("train", "train", BLUE), ("card_disjoint", "card-disjoint", ORANGE),
          ("game_disjoint", "game-disjoint", GREEN))
CURRICULUM_EPOCH = 2.5  # sparse fields turn on at the first step of epoch 3

# The ten fields with the largest constant-predictor floor at the full
# model's best epoch (floor recovered as loss / (1 - pct/100)), i.e. the
# fields carrying the most loss mass -- see chart 2 and chart 3.
TOP_FIELDS = (
    "affected",
    "life_delta",
    "damage_taken",
    "power_delta",
    "toughness_delta",
    "zone_outcome",
    "keywords_gained",
    "blocker_legal",
    "cards_drawn",
    "min_blockers",
)


def best_epoch(rows: list[EpochSummary]) -> EpochSummary:
    return min(rows, key=lambda r: r.card_disjoint)


def style_axis(ax) -> None:
    ax.set_facecolor(BG)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _curriculum_axis(ax, max_epoch: int) -> None:
    """The dashed curriculum line, the epoch range and a tick every ten epochs."""
    ax.axvline(CURRICULUM_EPOCH, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xlim(0.5, max_epoch + 0.5)
    ax.xaxis.set_major_locator(MultipleLocator(10))


@dataclass(frozen=True)
class Heading:
    """A chart's bold title and the grey note under it, and where they sit."""

    title: str
    note: str
    x: float
    title_y: float
    note_y: float


def _heading(fig, heading: Heading) -> None:
    fig.suptitle(
        heading.title,
        x=heading.x,
        y=heading.title_y,
        ha="left",
        fontsize=13,
        color=INK,
        fontweight="bold",
    )
    fig.text(
        heading.x,
        heading.note_y,
        heading.note,
        fontsize=9,
        color=INK2,
        va="top",
    )


def _loss_range(runs: dict[str, list[EpochSummary]]) -> tuple[float, float]:
    """The shared y-range of chart 1: every loss from epoch 2, and the
    validation losses of epoch 1 (its training loss is off-scale)."""
    rows = [r for run in runs.values() for r in run]
    later = [getattr(r, s) for r in rows if r.epoch >= 2 for s, _l, _c in STRATA]
    first = [r.card_disjoint for r in rows if r.epoch == 1] + [
        r.game_disjoint for r in rows if r.epoch == 1
    ]
    values = later + first
    return min(values) - 0.25, max(values) + 0.4


def _annotate_epoch_one(ax, first: EpochSummary, y_hi: float) -> None:
    """Epoch-1 train loss is far off this scale (~15-16); the line is
    clipped at the axis top, and an offset, arrowed annotation gives
    the real value instead of stretching the axis to fit it."""
    ax.annotate(
        f"train {first.train:.1f}",
        xy=(1, y_hi),
        xytext=(7, y_hi - 0.55),
        fontsize=8,
        color=BLUE,
        ha="left",
        va="top",
        arrowprops={
            "arrowstyle": "-",
            "color": BLUE,
            "linewidth": 0.8,
            "shrinkA": 0,
            "shrinkB": 2,
        },
    )


def _loss_panel(ax, rows: list[EpochSummary], title: str, y_range: tuple[float, float]) -> None:
    y_lo, y_hi = y_range
    style_axis(ax)
    ax.set_title(title, fontsize=11.5, color=INK, fontweight="bold", loc="left")
    for skey, _slabel, color in STRATA:
        xs = [r.epoch for r in rows]
        ys = [getattr(r, skey) for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", zorder=3)
    _curriculum_axis(ax, max(r.epoch for r in rows))
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("epoch", fontsize=9.5, color=INK2)
    _annotate_epoch_one(ax, rows[0], y_hi)


def _legend(fig, entries, *, linewidth: float, x: float) -> None:
    """A frameless legend centred at ``x`` along the figure's foot, one column
    per ``(label, colour)``."""
    handles = [Line2D([0], [0], color=color, linewidth=linewidth, label=label)
               for label, color in entries]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        labelcolor=INK2,
        bbox_to_anchor=(x, 0.01),
    )


def _loss_legend(fig) -> None:
    _legend(fig, [(slabel, color) for _k, slabel, color in STRATA], linewidth=2, x=0.5)


def chart_losses(runs: dict[str, list[EpochSummary]], out_stub: Path) -> None:
    """Chart 1: train / card-disjoint / game-disjoint loss, one panel per variant."""
    fig, axes = plt.subplots(
        1, len(VARIANTS), figsize=(15.2, 4.4), sharey=True, facecolor=BG,
    )
    fig.subplots_adjust(top=0.74, bottom=0.20, left=0.06, right=0.985, wspace=0.08)
    y_range = _loss_range(runs)
    for ax, (key, title, _color) in zip(axes, VARIANTS):
        _loss_panel(ax, runs[key], title, y_range)
    axes[0].set_ylabel("loss", fontsize=9.5, color=INK2)
    _loss_legend(fig)
    _heading(fig, Heading(
        "Loss by stratum, per training run",
        "Dashed line: sparse-field curriculum turns on at epoch 3, so loss is not comparable\n"
        "across it. Epoch-1 training loss is off-scale; annotated instead of stretching the axis.",
        x=0.03, title_y=0.965, note_y=0.88,
    ))
    _save(fig, out_stub)


def _field_series(rows: list[EpochSummary], fname: str) -> tuple[list[int], list[float]]:
    """The epochs a field has an explained-% in, and those values."""
    xs, ys = [], []
    for r in rows:
        v = r.fields.get(fname)
        if v is None or v[1] is None:
            continue
        xs.append(r.epoch)
        ys.append(v[1])
    return xs, ys


def _field_panel(ax, rows: list[EpochSummary], fname: str, max_epoch: int) -> None:
    style_axis(ax)
    xs, ys = _field_series(rows, fname)
    ax.plot(xs, ys, color=BLUE, linewidth=2, solid_capstyle="round", zorder=3)
    _curriculum_axis(ax, max_epoch)
    ax.set_title(fname, fontsize=10.5, color=INK, fontweight="bold", loc="left")
    ax.set_ylim(-10, 100)
    ax.axhline(0, color=RULE, linewidth=0.8, zorder=1)
    if ys:
        ax.annotate(
            f"{ys[-1]:g}%",
            xy=(xs[-1], ys[-1]),
            xytext=(2, 2),
            textcoords="offset points",
            fontsize=8.5,
            color=INK2,
        )


def chart_per_field(full_rows: list[EpochSummary], out_stub: Path) -> None:
    """Chart 2: explained-% per epoch, full model, one panel per field."""
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.6), sharey=True, facecolor=BG)
    fig.subplots_adjust(top=0.80, bottom=0.09, left=0.035, right=0.965, hspace=0.45, wspace=0.12)
    max_epoch = max(r.epoch for r in full_rows)
    for ax, fname in zip(axes.flat, TOP_FIELDS):
        _field_panel(ax, full_rows, fname, max_epoch)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("explained %", fontsize=9, color=INK2)
    _heading(fig, Heading(
        "Per-field explained %, full model (card-disjoint validation)",
        "explained % = 1 - loss / constant-predictor loss, per output field. Fields ordered\n"
        "by loss mass at epoch 39, largest first. Dashed line: curriculum turns on at epoch 3.",
        x=0.02, title_y=0.97, note_y=0.885,
    ))
    _save(fig, out_stub)


def chart_paired(full_best: EpochSummary, identity_best: EpochSummary, out_stub: Path) -> None:
    """Chart 3: explained-% at each run's best epoch, full vs identity, paired bars."""
    fig, ax = plt.subplots(figsize=(9.5, 5.6), facecolor=BG)
    fig.subplots_adjust(top=0.78, bottom=0.16, left=0.16, right=0.93)
    style_axis(ax)
    ax.grid(axis="x", visible=False)

    fields = list(TOP_FIELDS)
    full_vals = [full_best.fields[f][1] for f in fields]
    ident_vals = [identity_best.fields[f][1] for f in fields]

    y = list(range(len(fields)))
    h = 0.34
    ax.barh([v + h / 2 for v in y], full_vals, height=h, color=BLUE, zorder=3)
    ax.barh([v - h / 2 for v in y], ident_vals, height=h, color=ORANGE, zorder=3)
    for v, fv, iv in zip(y, full_vals, ident_vals):
        # Labels for a tied pair would otherwise print on top of each other:
        # stagger them away from each other instead of both on the bar's centre.
        stagger = 0.03 if fv == iv else 0
        _bar_label(ax, fv, v + h / 2 + stagger)
        _bar_label(ax, iv, v - h / 2 - stagger)

    ax.set_yticks(y)
    ax.set_yticklabels(fields, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=RULE, linewidth=0.8, zorder=1)
    ax.set_xlim(min(0, min(ident_vals) - 5), max(max(full_vals), max(ident_vals)) + 10)
    ax.set_xlabel("explained % at the run's own best epoch", fontsize=9.5, color=INK2)

    _legend(fig, [("full model", BLUE), ("identity baseline", ORANGE)], linewidth=8, x=0.55)
    _heading(fig, Heading(
        "Full vs identity: where reading the ability text helps",
        f"full model best epoch {full_best.epoch}; "
        f"identity baseline best epoch {identity_best.epoch}.",
        x=0.03, title_y=0.965, note_y=0.885,
    ))
    _save(fig, out_stub)


def _bar_label(ax, value: float, y: float) -> None:
    """``value`` as a percentage just past the end of its bar."""
    ax.text(value + 1, y, f"{value:g}%", va="center", fontsize=8.5, color=INK2)


def _save(fig, out_stub: Path) -> None:
    out_stub.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stub.with_suffix(".svg"), facecolor=BG)
    fig.savefig(out_stub.with_suffix(".png"), facecolor=BG, dpi=200)
    plt.close(fig)
    print(f"wrote {out_stub.with_suffix('.svg')}")
    print(f"wrote {out_stub.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--prefix", required=True,
                    help="the runs' shared name prefix: <runs-dir>/<prefix>-<variant>/train.log")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name-prefix", required=True, help="prefixes every chart's file name")
    args = ap.parse_args()

    runs = {}
    for key, _title, _color in VARIANTS:
        log = args.runs_dir / f"{args.prefix}-{key}" / "train.log"
        runs[key] = parse_epoch_summaries(log.read_text(encoding="utf-8", errors="replace")
                                          .splitlines())

    full_rows = runs["full-textless-corpus"]
    identity_rows = runs["identity"]
    full_best = best_epoch(full_rows)
    identity_best = best_epoch(identity_rows)

    chart_losses(runs, args.out_dir / f"{args.name_prefix}losses-by-stratum")
    chart_per_field(full_rows, args.out_dir / f"{args.name_prefix}per-field")
    chart_paired(full_best, identity_best, args.out_dir / f"{args.name_prefix}per-field-paired")


if __name__ == "__main__":
    main()
