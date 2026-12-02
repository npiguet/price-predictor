"""Counts from the corpus: planned-block labels, lethal hits and rule families.

Its figures are drawn for the gen-2 record, and planned-block-labels for the
knowledge-probes record too; their titles state each record's findings.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
from chart_style import save
from matplotlib.patches import Patch

from make_charts_parts.data import csv
from make_charts_parts.style import INK, INK_SOFT, PURPLE, PURPLE_SOFT

#: The planned-block chart's three meanings: the AI's block plan, a refusal the rules
#: make, and a creature no static restricts.
PLAN, RULE, NEUTRAL = "#b8336a", "#4b2a86", "#a9a9a9"
#: Each total of ``legality_planned_blocks.csv``, its title, and the counts drawn against it:
#: ``(count, label, colour)``.
BLOCK_LABEL_GROUPS = [
    ("forbidden blockers listed", "of the {:,} \"may not block\" labels in real decisions", [
        ("naming a creature the snapshot shows blocking",
         "name a creature the AI already planned to block with", PLAN),
        ("naming no restricting static", "name a creature no static restricts", NEUTRAL),
        ("naming a tapped creature", "name a tapped creature, which the rules forbid",
         RULE)]),
    ("blockers records", "of the {:,} real block-legality records", [
        ("whose snapshot shows blocks the AI had already planned",
         "show blocks the AI had already planned on the board", PLAN)]),
    ("attackers anchoring a record, per game and turn",
     "of the {:,} attackers anchoring a record in a game's turn, where the AI's blocking "
     "code asks\nabout each attacker again at every stage of filling in its plan", [
         ("anchoring more than one real record",
          "anchor more than one \"real\" decision", PLAN)]),
]


def block_label_bars(count: dict[str, int]) -> list[tuple]:
    """``(kind, label, share, (count, colour))`` per line: a title per total the CSV holds,
    then a bar per count of it the CSV holds."""
    bars = []
    for total_key, title, parts in BLOCK_LABEL_GROUPS:
        if total_key in count:
            bars.append(("title", title.format(count[total_key]), None, None))
            bars += [("bar", label, count[key] / count[total_key], (count[key], colour))
                     for key, label, colour in parts if key in count]
    return bars


def draw_group_title(ax, label: str, y: float) -> float:
    """A group's title, capitalised, at ``y``; returns the y of the bar below it."""
    y += 0.2 + 0.2 * label.count("\n")
    ax.text(-0.86, y, label[0].upper() + label[1:], fontsize=9, fontweight="bold",
            color=INK, va="center")
    return y + 0.7 + 0.2 * label.count("\n")


def draw_share_bar(ax, y: float, bar: tuple) -> None:
    """One count's share of its total, over a grey full bar, named at its left."""
    _, label, share, (n, colour) = bar
    ax.barh(y, 1, height=0.62, color="#eeeeee", lw=0)
    ax.barh(y, share, height=0.62, color=colour, lw=0)
    ax.text(share + 0.012, y, f"{share:.0%}", va="center", fontsize=10, fontweight="bold",
            color=INK)
    ax.text(-0.03, y, f"{label}  ({n:,})", va="center", ha="right", fontsize=8.4, color=INK)


def draw_block_bars(ax, bars: list[tuple]) -> float:
    """Every title and bar, top down; returns the y below the last."""
    y = 0.0
    for bar in bars:
        if bar[0] == "title":
            y = draw_group_title(ax, bar[1], y)
        else:
            draw_share_bar(ax, y, bar)
            y += 0.8
    return y


def planned_block_labels() -> None:
    """How many "may not block" labels name a creature already in the AI's block plan.

    Each bar is one count of ``legality_planned_blocks.csv`` against the total it belongs
    to. The CSV gives no overlaps between the sub-counts, so they are not stacked.
    """
    t = csv("legality_planned_blocks.csv")
    t.columns = ["what", "count"]
    bars = block_label_bars({w.strip(): c for w, c in zip(t.what, t["count"])})
    extra_lines = sum(label.count("\n") for kind, label, _, _ in bars if kind == "title")
    height = 0.42 * (len(bars) + extra_lines) + 1.45
    fig = plt.figure(figsize=(9.0, height))
    ax = fig.add_axes([0.43, 0.8 / height, 0.5, 1 - 1.5 / height])
    y = draw_block_bars(ax, bars)
    ax.set_ylim(y - 0.3, -0.3)
    ax.set_xlim(0, 1)
    ax.axis("off")
    fig.text(0.005, 1 - 0.12 / height, "In the game-disjoint validation stratum, most \"may not "
             "block\" labels are the AI's own block plan;\na tapped creature, a refusal the rules "
             "make, is one label in fourteen", ha="left", va="top", fontsize=10.5, color=INK)
    fig.legend(handles=[Patch(color=PLAN, label="the AI's block plan"),
                        Patch(color=RULE, label="a refusal the rules make"),
                        Patch(color=NEUTRAL, label="no static ability restricts the creature")],
               loc="lower left", bbox_to_anchor=(0.0, 0.3 / height), ncol=3, fontsize=8)
    fig.text(0.005, 0.1 / height, "Decisions the collector counted as real. The sub-counts may "
             "overlap, so they are not stacked.", fontsize=7.6, color=INK_SOFT)
    save(fig, "planned-block-labels")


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
