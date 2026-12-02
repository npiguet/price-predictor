"""Counts from the corpus and the pilots: planned-block labels, lethal hits, rule families
and the noise pilots."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from _lib.style import GRAY
from chart_style import save, shade
from matplotlib.patches import Patch

from make_charts_parts.data import csv
from make_charts_parts.style import GEN1_GRAY, INK, INK_SOFT, PURPLE, PURPLE_SOFT, SLATE


def planned_block_labels() -> None:
    """How many "may not block" labels name a creature already in the AI's block plan.

    Each bar is one count of ``legality_planned_blocks.csv`` against the total it belongs
    to. The CSV gives no overlaps between the sub-counts, so they are not stacked.
    """
    t = csv("legality_planned_blocks.csv")
    t.columns = ["what", "count"]
    count = {w.strip(): c for w, c in zip(t.what, t["count"])}
    plan, rule, neutral = "#b8336a", "#4b2a86", "#a9a9a9"
    groups = [
        ("forbidden blockers listed", "of the {:,} \"may not block\" labels in real decisions", [
            ("naming a creature the snapshot shows blocking",
             "name a creature the AI already planned to block with", plan),
            ("naming no restricting static", "name a creature no static restricts", neutral),
            ("naming a tapped creature", "name a tapped creature, which the rules forbid",
             rule)]),
        ("blockers records", "of the {:,} real block-legality records", [
            ("whose snapshot shows blocks the AI had already planned",
             "show blocks the AI had already planned on the board", plan)]),
        ("attackers anchoring a record, per game and turn",
         "of the {:,} attackers anchoring a record in a game's turn, where the AI's blocking "
         "code asks\nabout each attacker again at every stage of filling in its plan", [
             ("anchoring more than one real record",
              "anchor more than one \"real\" decision", plan)]),
    ]
    bars = []
    for total_key, title, parts in groups:
        if total_key not in count:
            continue
        bars.append(("title", title.format(count[total_key]), None, None))
        for key, label, colour in parts:
            if key in count:
                bars.append(("bar", label, count[key] / count[total_key], (count[key], colour)))
    extra_lines = sum(label.count("\n") for kind, label, _, _ in bars if kind == "title")
    height = 0.42 * (len(bars) + extra_lines) + 1.45
    fig = plt.figure(figsize=(9.0, height))
    ax = fig.add_axes([0.43, 0.8 / height, 0.5, 1 - 1.5 / height])
    y = 0.0
    for kind, label, share, extra in bars:
        if kind == "title":
            y += 0.2 + 0.2 * label.count("\n")
            ax.text(-0.86, y, label[0].upper() + label[1:], fontsize=9, fontweight="bold",
                    color=INK, va="center")
            y += 0.7 + 0.2 * label.count("\n")
            continue
        n, colour = extra
        ax.barh(y, 1, height=0.62, color="#eeeeee", lw=0)
        ax.barh(y, share, height=0.62, color=colour, lw=0)
        ax.text(share + 0.012, y, f"{share:.0%}", va="center", fontsize=10, fontweight="bold",
                color=INK)
        ax.text(-0.03, y, f"{label}  ({n:,})", va="center", ha="right", fontsize=8.4,
                color=INK)
        y += 0.8
    ax.set_ylim(y - 0.3, -0.3)
    ax.set_xlim(0, 1)
    ax.axis("off")
    fig.text(0.005, 1 - 0.12 / height, "In the game-disjoint validation stratum, most \"may not "
             "block\" labels are the AI's own block plan;\na tapped creature, a refusal the rules "
             "make, is one label in fourteen", ha="left", va="top", fontsize=10.5, color=INK)
    fig.legend(handles=[Patch(color=plan, label="the AI's block plan"),
                        Patch(color=rule, label="a refusal the rules make"),
                        Patch(color=neutral, label="no static ability restricts the creature")],
               loc="lower left", bbox_to_anchor=(0.0, 0.3 / height), ncol=3, fontsize=8)
    fig.text(0.005, 0.1 / height, "Decisions the collector counted as real. The sub-counts may "
             "overlap, so they are not stacked.", fontsize=7.6, color=INK_SOFT)
    save(fig, "planned-block-labels")


def values_above(ax, xs, ys) -> None:
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:g}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.6)


def noise_pilot() -> None:
    """The three stage-0 pilots: validation measures as a change from ratio 0.1, then the
    cache measures and the value head beside gen-1's shipped cache."""
    p = csv("noise_pilot.csv").set_index("measure")
    g3 = csv("gate3.csv").set_index("checkpoint")
    ratios = ["0.05", "0.1", "0.2"]
    xs = np.arange(3)
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.9),
                             gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1], "wspace": 0.42})
    val = [("card-disjoint loss, epoch 3", "card-disjoint loss", "o"),
           ("game-disjoint loss, epoch 3", "game-disjoint loss", "s"),
           ("gate F1, epoch 3", "the affected gate's F1", "D"),
           ("zone accuracy, epoch 3", "zone accuracy", "^")]
    ax = axes[0]
    for k, (row, label, marker) in enumerate(val):
        v = p.loc[row, [f"ratio {r}" for r in ratios]].astype(float).values
        change = 100 * (v / v[1] - 1)
        ax.plot(xs + (k - 1.5) * 0.04, change, marker=marker, ms=5, lw=1.2,
                color=[PURPLE, PURPLE_SOFT, SLATE, GRAY][k], label=label)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhspan(-2, 2, color="#f0f0f0", lw=0, zorder=0)
    ax.set_ylim(-6, 6)
    ax.set_ylabel("% change from ratio 0.1")
    ax.set_title("validation, epoch 3", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", ncol=1)
    ax.text(2.25, -5.6, "grey band: ±2%", fontsize=7.5, color=INK_SOFT, ha="right")
    cache = [("top_component_share", "top component's share\nof e's variance", 0.30,
              "gate 3's limit"),
             ("participation_ratio", "participation ratio of e", None, None),
             ("mean_pairwise_cosine", "mean pairwise cosine of e", None, None)]
    for ax, (col, label, limit, limit_label) in zip(axes[1:4], cache):
        v = [g3.loc[f"noise pilot {r}", col] for r in ratios]
        ax.plot(xs, v, color=PURPLE, lw=1.4, marker="o", ms=6, zorder=3)
        ax.axhline(g3.loc["gen-1", col], color=GEN1_GRAY, lw=1.0, ls="--")
        ax.text(2.3, g3.loc["gen-1", col], f"gen-1's cache\n{g3.loc['gen-1', col]:g}",
                fontsize=7.3, color=GEN1_GRAY, ha="right", va="bottom")
        if limit is not None:
            ax.axhline(limit, color=INK, lw=1.0)
            ax.text(2.3, 0.02, f"solid line: {limit_label}, {limit:.2f}", fontsize=7.3,
                    color=INK, va="bottom", ha="right")
        values_above(ax, xs, v)
        top = max(max(v), g3.loc["gen-1", col], limit or 0)
        ax.set_ylim(0, top * 1.3)
        ax.set_title(label, fontsize=10)
    v = p.loc["value-head training loss, epoch 3", [f"ratio {r}" for r in ratios]].astype(float)
    ax = axes[4]
    ax.plot(xs, v.values, color=PURPLE, lw=1.4, marker="o", ms=6)
    values_above(ax, xs, v.values)
    ax.set_ylim(0, 2.6)
    ax.set_title("value-head training loss,\nepoch 3", fontsize=10)
    for ax in axes:
        ax.set_xticks(xs, ratios)
        ax.set_xlim(-0.4, 2.4)
        ax.set_xlabel("noise ratio")
        ax.grid(axis="x", visible=False)
        ax.axvspan(0.75, 1.25, color=shade(PURPLE, 0.1), lw=0, zorder=0)
    fig.suptitle("Noise pilots, three epochs on gen-1's corpus: the losses differ by about 2%, "
                 "while ratio 0.1 (shaded) gives e the smallest top\ncomponent and the most "
                 "directions, 0.2 breaks gate 3's limit, and the value head worsens as the "
                 "noise grows", x=0.01, ha="left", y=1.08)
    save(fig, "noise-pilot")


def lethal_hits() -> None:
    """Each kind of damage in 40 training shards, split into lethal and not lethal."""
    t = csv("lethal_hits_in_corpus.csv")
    t.columns = ["what", "lethal", "not_lethal"]
    labels = {"a spell or ability's damage to a targeted creature":
              "a spell or ability's damage\nto a targeted creature",
              "its damage to a creature it did not target":
              "a spell or ability's damage\nto a creature it did not target",
              "-X/-X on a targeted creature": "-X/-X on a targeted creature",
              "combat damage to a creature": "combat damage to a creature"}
    fig, ax = plt.subplots(figsize=(9.0, 0.62 * len(t) + 1.4))
    lethal, short_c = PURPLE, PURPLE_SOFT
    for i, r in t.iterrows():
        y = len(t) - 1 - i
        n = r.lethal + r.not_lethal
        share = r.lethal / n
        ax.barh(y, share, height=0.6, color=lethal, edgecolor="white", lw=1)
        ax.barh(y, 1 - share, left=share, height=0.6, color=short_c, edgecolor="white", lw=1)
        ax.text(share / 2, y, f"{share:.0%}  ({r.lethal:,} hits)", ha="center", va="center",
                fontsize=8.4, color="white")
        ax.text(share + (1 - share) / 2, y, f"{1 - share:.0%}  ({r.not_lethal:,} hits)",
                ha="center", va="center", fontsize=8.4, color=INK)
        ax.text(1.015, y, f"{n:,} hits", ha="left", va="center", fontsize=8.4, color=INK)
    ax.text(1.015, len(t) - 0.45, "total", ha="left", va="bottom", fontsize=8.4,
            color=INK_SOFT)
    ax.set_yticks(range(len(t)), [labels.get(w, w) for w in t.what][::-1], fontsize=8.6)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("share of the row's hits")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=lethal, label="lethal: the creature died"),
                       Patch(color=short_c, label="not lethal: the creature survived")],
              loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=8.4)
    ax.set_axisbelow(True)
    ax.set_title("Training data, not model predictions: hits on a creature recorded in 40 "
                 "training shards (2,000 records\neach), by kind of hit, split by whether the "
                 "creature died in Forge's game. A hit is one creature taking\ndamage or −X/−X "
                 "from one event", fontsize=10.5)
    save(fig, "lethal-hits")


def rule_families() -> None:
    """Distinct texts and games per rule family, on a log scale; a family with none is
    written in place of its bar."""
    t = csv("rule_families.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 0.42 * len(t) + 1.6), sharey=True)
    for ax, (col, label) in zip(axes, (("distinct texts", "distinct texts"),
                                       ("games", "games"))):
        for i, r in t.iterrows():
            y = len(t) - 1 - i
            v = r[col]
            if v > 0:
                ax.barh(y, v, height=0.62, color=PURPLE, lw=0)
                ax.text(v * 1.12, y, f"{v:,}", va="center", fontsize=8.2, color=INK)
            else:
                ax.text(1.12, y, "0", va="center", fontsize=8.2, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(1, 2e6 if col == "games" else 6e4)
        ax.set_xticks([10 ** k for k in range(6 if col == "games" else 5)])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylim(-0.6, len(t) - 0.4)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"{label} (log scale)")
        ax.grid(axis="y", visible=False)
        ax.set_title(label, fontsize=10)
    axes[0].set_yticks(range(len(t)), list(t["rule family"])[::-1])
    fig.suptitle("Rule families in the rarity table span nearly three orders of magnitude, in "
                 "texts and in games; cypher has none", x=0.01, ha="left", y=1.02)
    save(fig, "rule-families")
