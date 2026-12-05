"""Render the figures embedded in experiments/2026-08-29-draft-agent-behaviour.md.

Reads the probe outputs the d-scripts wrote into one battery's run directory
(``--probes-dir``) and writes ``2026-08-29-draft-*.png`` / ``.svg`` into
``--images-dir`` (``experiments/images/`` for the record). Requires matplotlib
(``pip install matplotlib``).

The titles state that record's findings, and the axis ranges (the constants at
the top of this script) were fitted to its numbers: a battery re-run for
another record needs its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.csvio import read_csv
from _lib.style import BLUE, GRAY, GREEN, ORANGE, RED, figure_saver, plt, use_probe_style
from draft_probes import d1_channels as d1
from draft_probes import d2_pickorder as d2
from draft_probes import d3_exchange as d3
from draft_probes import d4_commitment as d4
from draft_probes import d7_contextprobe as d7
from draft_probes import d8_duplicates as d8
from draft_probes import d10_rewardcolour as d10
from draft_probes import d11_winratecolour as d11
from draft_probes.probe_lib import colours_best_first

from price_predictor.domain.value_objects import WUBRG

PREFIX = "2026-08-29-draft"

# Roughly the five colours as Magic prints them, darkened enough to read on white.
PIE = {"W": "#c9b071", "U": "#2f6fb5", "B": "#4b4b55", "R": "#c0392b", "G": "#3f8f4f"}
GENS = ["gen1", "gen3", "gen4"]
# The four agents the per-generation figures draw; gen4b dashed.
ALL_GENS = ("gen1", "gen3", "gen4", "gen4b")
GEN_LABEL = {"gen1": "gen-1", "gen3": "gen-3", "gen4": "gen-4",
             "gen4b": "gen-4 sibling"}
GEN_COLOUR = {"gen1": GRAY, "gen3": ORANGE, "gen4": BLUE, "gen4b": GREEN}

# Axis ranges fitted to the numbers of the record's run
# (experiments/2026-08-29-draft-agent-behaviour.md).
CHANNELS_XMAX = 0.56
PICK_ORDER_YLIM = (0.1, 0.78)
LEVERAGE_YMAX = 0.68
COMMITMENT_YMAX = 22
POOL_SHARE_YMAX = 0.42
CONTEXT_AUC_YLIM = (0.42, 1.0)
CONTEXT_R2_YMAX = 0.72


def load(probes: Path, name: str) -> dict:
    return json.loads((probes / name).read_text(encoding="utf-8"))


def gen_line_style(gen: str) -> str:
    """The sibling run is dashed beside the solid generations."""
    return "--" if gen == "gen4b" else "-"


def drawn_gens(models: dict) -> list[str]:
    """The agents of ``ALL_GENS`` a probe output holds results for."""
    return [gen for gen in ALL_GENS if models.get(gen)]


def twin_legend(ax, ax2, **kwargs) -> None:
    """One legend on ``ax`` holding the lines of both it and its twin."""
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, **kwargs)


def _channel_cells(probes: Path) -> list[dict]:
    """gen-4's rows of d1's placebo table (one per block and pack), POOL to TAKEN, pack 1 to 3."""
    rows = {(r["block"], r["pack"]): r for r in read_csv(probes / d1.PLACEBO_TABLE)
            if r["model"] == "gen4"}
    return [rows[(b, str(p))] for b in d1.BLOCKS for p in d1.PACKS]


def _channel_rows(probes: Path) -> tuple[list[str], list[float], list[float]]:
    """gen-4's blocks by pack: a label, the observed and the placebo flip rate."""
    cells = _channel_cells(probes)
    labels = [f"{r['block']}  pack {r['pack']}\n({float(r['mean_size']):.0f} cards)"
              for r in cells]
    return (labels, [float(r["observed_flip"]) for r in cells],
            [float(r["placebo_flip"]) for r in cells])


def _ratio_labels(ax, y, obs, plc) -> None:
    for yi, o, p in zip(y, obs, plc):
        ax.text(max(o, p) + 0.008, yi, f"×{o / p:.1f}", va="center", fontsize=9,
                color=BLUE if o / p > 1.5 else GRAY)


def fig_channels(probes: Path, save: Callable) -> None:
    """Each block against a random substitution of its own size, by pack."""
    labels, obs, plc = _channel_rows(probes)
    y = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.barh(y + 0.19, obs, height=0.36, color=[BLUE] * 3 + [GRAY] * 6,
            label="blanking the block")
    ax.barh(y - 0.19, plc, height=0.36, color="none", edgecolor=RED, hatch="///",
            label="blanking that many random cards")
    _ratio_labels(ax, y, obs, plc)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("share of picks that change")
    ax.set_xlim(0, CHANNELS_XMAX)
    # Below the axes: the bars fill the plot area at every height, so any
    # in-axes corner collides with one of them.
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.14))
    ax.set_title("Erasing what the others took moves fewer picks than erasing "
                 "noise\nof the same size; only the drafter's own pool clears its "
                 "placebo")
    save(fig, "channels")


def _colour_chain_series(probes: Path) -> list[tuple[str, np.ndarray]]:
    """Each step's WUBRG values: the games, the reward, two policies' first picks."""
    games = np.array(load(probes, d11.OUTPUT)["fits"][d11.CHAIN_FIT]["beta"][:len(WUBRG)])
    reward_colour = load(probes, d10.OUTPUT)
    reward = np.array(reward_colour["fits"][d10.REWARD_FIT]["beta"][:len(WUBRG)])
    p1p1 = {gen: np.array(reward_colour["p1p1_colour_mean"][gen]) for gen in ("gen1", "gen4")}
    return [
        ("Forge's\nself-play games", games),
        ("the scorer's\nreward", reward),
        ("gen-4's\nfirst pick", p1p1["gen4"]),
        ("gen-1's\nfirst pick", p1p1["gen1"]),
    ]


def _colour_path(ax, xs: list[float], colour: str, ranks: list[int]) -> None:
    """One colour's ranks: a line through the chain, a lone dot for the control."""
    marker = dict(color=PIE[colour], ms=9, markeredgecolor="white", markeredgewidth=1.2,
                  zorder=3)
    ax.plot(xs[:3], ranks[:3], "-o", lw=2.4, **marker)
    ax.plot(xs[3], ranks[3], "o", **marker)
    ax.text(xs[0] - 0.12, ranks[0], colour, ha="right", va="center",
            fontsize=11, fontweight="bold", color=PIE[colour])
    ax.text(xs[-1] + 0.14, ranks[-1], colour, ha="left", va="center",
            fontsize=11, fontweight="bold", color=PIE[colour])


def fig_colour_chain(probes: Path, save: Callable) -> None:
    """Where each colour ranks at every step from Forge's games to the pick."""
    series = _colour_chain_series(probes)
    orders = [colours_best_first(v) for _, v in series]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    xs = [0, 1, 2, 3.55]
    for c in WUBRG:
        _colour_path(ax, xs, c, [1 + order.index(c) for order in orders])
    ax.axvline(2.78, color=GRAY, lw=0.8, ls=":")
    ax.text(3.55, 5.42, "control: never trained on a game result",
            fontsize=8, color=GRAY, va="bottom", ha="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([s for s, _ in series], fontsize=9)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylim(5.5, 0.5)
    ax.set_ylabel("rank among the five colours")
    ax.set_xlim(-0.5, 4.1)
    ax.grid(axis="x", visible=False)
    ax.set_title("White and green carry through the whole chain;\nblue and red "
                 "swap places between the games and the models")
    save(fig, "colour-chain")


def fig_pick_order(probes: Path, save: Callable) -> None:
    """Agreement of each generation's pick order with the models below it."""
    sp = load(probes, d2.OUTPUT)["part3_attribution"]["spearman"]
    x = np.arange(3)
    lines = [("the scorer's card values", d2.SCORER_SOURCE, BLUE, "-"),
             ("encoder PC2 (winnability)", d2.PC2_SOURCE, GREEN, "--"),
             ("encoder PC1 (played rate)", d2.PC1_SOURCE, ORANGE, "--")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, key, col, ls in lines:
        v = [sp[g][key]["spearman"] for g in GENS]
        ax.plot(x, v, ls, color=col, marker="o", lw=2.2, ms=7, label=label)
        ax.text(2.06, v[-1], f"{v[-1]:.2f}", color=col, va="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([GEN_LABEL[g] for g in GENS])
    ax.set_xlim(-0.15, 2.45)
    ax.set_ylim(*PICK_ORDER_YLIM)
    ax.set_ylabel("Spearman with the first-pick card ranking")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Every generation's pick order moves toward the two models\n"
                 "underneath it")
    save(fig, "pick-order")


def _per_pick_means(leverage: list[d3.Leverage],
                    value: Callable[[d3.Leverage], float | None]) -> tuple[list[int], list[float]]:
    """The picks within the pack, and the mean of ``value`` at each. A null (the
    probe writes a NaN as null) counts as NaN, so a pick holding one is not drawn."""
    by_pick: dict[int, list[float]] = defaultdict(list)
    for r in leverage:
        v = value(r)
        by_pick[r.pick].append(np.nan if v is None else v)
    picks = sorted(by_pick)
    return picks, [float(np.mean(by_pick[p])) for p in picks]


def fig_leverage(probes: Path, save: Callable) -> None:
    """Where in a pack the generations disagree."""
    lev = [d3.Leverage(**r) for r in load(probes, d3.OUTPUT)["leverage"]]
    picks, kl = _per_pick_means(lev, lambda r: r.kl_gen1_gen4)
    _, over = _per_pick_means(lev, lambda r: r.disagree_over_baseline)
    _, raw = _per_pick_means(lev, lambda r: r.disagree_gen1_gen4)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(picks, raw, "-o", color=GRAY, lw=1.8, ms=5,
            label="picks where gen-1 and gen-4 differ")
    ax.plot(picks, over, "-o", color=BLUE, lw=2.4, ms=6,
            label="the same, divided by what chance would give")
    ax.set_xlabel("pick within the pack")
    ax.set_ylabel("share of picks")
    ax.set_ylim(0, LEVERAGE_YMAX)
    ax.set_xticks(range(1, 16, 2))
    ax2 = ax.twinx()
    ax2.plot(picks, kl, "--", color=ORANGE, lw=2.0,
             label="KL(gen-1 ‖ gen-4)")
    ax2.set_ylabel("KL (nats)", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(ORANGE)
    twin_legend(ax, ax2, frameon=False, fontsize=9, loc="lower left")
    ax.set_title("The generations diverge where the pack still offers a choice,\n"
                 "and agree once it is down to the last few cards")
    save(fig, "leverage")


def fig_commitment(probes: Path, save: Callable) -> None:
    """The pull toward the pool's colours, and the pool's share of the tokens."""
    m = {gen: [d4.ClockSlope(**r) for r in rows]
         for gen, rows in load(probes, d4.OUTPUT)["models"].items()}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for gen in drawn_gens(m):
        ax.plot([r.clock for r in m[gen]], [r.slope for r in m[gen]], "o",
                color=GEN_COLOUR[gen], lw=2.0, ms=5, label=GEN_LABEL[gen],
                ls=gen_line_style(gen))
    ax.set_xlabel("pick number in the draft")
    ax.set_ylabel("logit pull per unit of the pool's own colour")
    ax.set_ylim(0, COMMITMENT_YMAX)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    ax2 = ax.twinx()
    rows = m["gen4"]
    ax2.fill_between([r.clock for r in rows],
                     [r.pool_token_share for r in rows], color=GRAY, alpha=0.13)
    ax2.set_ylabel("pool's share of the tokens (shaded)", color=GRAY)
    ax2.set_ylim(0, POOL_SHARE_YMAX)
    ax2.tick_params(axis="y", colors=GRAY)
    ax2.grid(False)
    ax.set_title("Commitment to the pool's colours nearly triples across a draft,\n"
                 "and gen-1 hardens as much as gen-4")
    save(fig, "commitment")


DOSES = [1, 2, 3]


def _dose_ladder(ax, gen: str, d: dict[int, d8.DoseRow]) -> None:
    ax.errorbar(DOSES, [d[k].effect_mean for k in DOSES],
                yerr=[d[k].effect_se for k in DOSES], fmt="o",
                color=GEN_COLOUR[gen], lw=2.0, ms=6, capsize=3,
                ls=gen_line_style(gen), label=GEN_LABEL[gen])


def _similarity_curve(ax, gen: str, d: dict[int, d8.DoseRow]) -> None:
    buckets = d[1].by_similarity
    ax.plot([0.5 * (b.cos_lo + b.cos_hi) for b in buckets],
            [b.mean for b in buckets], "o", color=GEN_COLOUR[gen],
            lw=2.0, ms=6, ls=gen_line_style(gen))


def fig_duplicates(probes: Path, save: Callable) -> None:
    """The redundancy bonus: dose ladder, and by how alike the two cards are."""
    m = {gen: {int(dose): d8.DoseRow.read(row) for dose, row in per_dose.items()}
         for gen, per_dose in load(probes, d8.OUTPUT)["models"].items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    for gen in drawn_gens(m):
        _dose_ladder(a1, gen, m[gen])
        _similarity_curve(a2, gen, m[gen])
    a1.axhline(0, color=GRAY, lw=0.8)
    a1.plot(DOSES, [m["gen4"][k].placebo_mean for k in DOSES],
            ":", color=RED, lw=1.8, label="a third card nobody copied")
    a1.set_xticks(DOSES)
    a1.set_xlabel("copies already in the pool")
    a1.set_ylabel("change in the card's centred logit")
    a1.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    a1.set_title("Owning a copy raises the card's value")
    a2.set_xlabel("how alike the two candidate cards are (cosine)")
    a2.set_ylabel("effect of one copy")
    a2.set_ylim(0, None)
    a2.set_title("Part of it is resemblance, but not all")
    fig.suptitle("The redundancy bonus is largest in gen-1, the one generation "
                 "that never trained against the reward", fontsize=11)
    fig.tight_layout()
    save(fig, "duplicates")


def fig_context(probes: Path, save: Callable) -> None:
    """What a linear probe recovers from the trunk's summary token."""
    m = {gen: [d7.Window(**r) for r in rows]
         for gen, rows in load(probes, d7.OUTPUT)["models"].items()}
    xs = np.arange(len(m["gen4"]))
    lab = [f"{r.pick_lo}–{r.pick_hi}" for r in m["gen4"]]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(xs, [r.colour_auc for r in m["gen4"]], "-o", color=GREEN, lw=2.4,
            ms=6, label="the two colours the drafter finishes in (AUC)")
    ax.axhline(0.5, color=GRAY, lw=0.8, ls=":")
    ax.set_ylim(*CONTEXT_AUC_YLIM)
    ax.set_ylabel("AUC", color=GREEN)
    ax.tick_params(axis="y", colors=GREEN)
    ax2 = ax.twinx()
    for gen, col in (("gen4", BLUE), ("gen1", ORANGE)):
        ax2.plot(xs, [r.reward_r2 for r in m[gen]], "-s", color=col, lw=2.0,
                 ms=5, label=f"{GEN_LABEL[gen]}: the drafter's final score (R²)")
    ax2.set_ylabel("R²")
    ax2.set_ylim(0, CONTEXT_R2_YMAX)
    ax2.grid(False)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab)
    ax.set_xlabel("picks made so far")
    twin_legend(ax, ax2, frameon=False, fontsize=9, loc="lower right")
    ax.set_title("The colours are settled by pick 10, and gen-1 — the one "
                 "generation\nwhose value head was trained — reads the final "
                 "score better")
    save(fig, "context")


FIGURES = [fig_channels, fig_colour_chain, fig_pick_order, fig_leverage, fig_commitment,
           fig_duplicates, fig_context]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes-dir", type=Path, required=True,
                    help="The run directory the draft probes wrote their outputs to.")
    ap.add_argument("--images-dir", type=Path, required=True,
                    help="Where the figures go (experiments/images/ for the record).")
    args = ap.parse_args()
    use_probe_style()
    save = figure_saver(PREFIX, args.images_dir)
    for draw in FIGURES:
        draw(args.probes_dir, save)


if __name__ == "__main__":
    main()
