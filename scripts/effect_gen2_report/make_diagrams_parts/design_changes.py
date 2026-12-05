"""Diagram 6: where each of gen-2's design changes acts.

Drawn for the gen-2 record; its labels state that record's design.
"""

from __future__ import annotations

from chart_style import shade as tint

from make_diagrams_parts.primitives import (
    DEFECT,
    PROBE,
    RULE,
    SOFT,
    STRUCT,
    WHITE,
    arrow,
    box,
    canvas,
    save,
    tag,
    text,
)

#: The pipeline's stages, left to right, each with its changes:
#: (text, acts at collection time, came during the runs).
DESIGN_STAGES = [
    ("convert", "Forge scripts → sidecars", [
        ("whole chain encoded: trigger,\nExecute$ and sub-abilities", True, False),
        ("SVar labels renumbered\nby position", True, False),
        ("each charm mode its own line", True, False),
        ("holdout chosen on the\nchained template", True, False),
    ]),
    ("text to tokens", "vocabulary, keyword expansion", [
        ("script tokenizer deleted;\ncamel-case compounds split", False, False),
        ("keywords left as tokens; found\nby display name; templates filled", False, False),
        ("one keyword withheld\nfor the zero-shot check", False, False),
        ("every arm deleted the withheld\nkeyword instead of expanding it", False, True),
    ]),
    ("collect", "Forge AI + connector", [
        ("a random player in one match\nin four, at half its decisions", True, False),
        ("each charm mode recorded\nas its own ability", True, False),
        ("real decisions only, no what-if\nqueries; board in the dedup key", True, False),
        ("game-disjoint stratum drawn toward\nrare-keyword combats", True, False),
        ("corpus collected from scratch", True, False),
    ]),
    ("build-corpus", "curated training set", [
        ("rarity-weight ceiling set\nagainst the 99th percentile", False, False),
        ("rule families balanced;\noutcomes balanced within each", False, False),
        ("rare-keyword combats get\na budget of their own", False, False),
    ]),
    ("train", "encoder + effect predictor", [
        ("noise with the covariance\nof the e vectors", False, False),
        ("auxiliary value head reads\nthe script's values from e", False, False),
        ("a sweep over the width of e", False, False),
        ("lethality copies labelled\nby the damage rule", False, True),
        ("thermometer codes; \"at least k\"\nlabels for the value head", False, True),
    ]),
    ("evaluate", "gates + probes", [
        ("unseen texts reported per text\nand per rule family", False, False),
        ("no baselines: the knowledge\nprobes measure what they did", False, False),
        ("arms compared by hand", False, False),
    ]),
]


#: A stage column's width, the gap between columns, and the stage boxes' bottom edge.
STAGE_W, STAGE_GAP, STAGE_TOP = 3.9, 0.4, 11.6
#: The fill of a change fixed when the corpus is collected.
COLLECT_FC = tint(PROBE, 0.12)


def _change_box(ax, x: float, y: float, change: tuple) -> float:
    """One change's box, its top at ``y``; returns the top of the next one."""
    body, at_collection, in_run = change
    h = 0.5 + 0.42 * body.count("\n") + 0.42
    fc = COLLECT_FC if at_collection else WHITE
    ec = PROBE if at_collection else RULE
    box(ax, (x, y - h, STAGE_W, h), fc=fc, ec=DEFECT if in_run else ec,
        lw=1.5 if in_run else 1.0, ls=(0, (3, 2)) if in_run else "-", radius=0.14)
    text(ax, (x + 0.2, y - h / 2), body, size=9.2, ha="left", linespacing=1.25)
    if in_run:
        tag(ax, (x + STAGE_W - 0.12, y - 0.02), "during the runs", colour=DEFECT, size=7.0,
            ha="right")
    return y - (h + 0.22)


def _stage_column(ax, i: int, stage: tuple) -> float:
    """One stage's box, its arrow to the next, and its changes below; returns the y below
    the last change."""
    name, sub, changes = stage
    x = 0.3 + i * (STAGE_W + STAGE_GAP)
    box(ax, (x, STAGE_TOP, STAGE_W, 1.15), fc=STRUCT, ec=STRUCT, radius=0.22, z=3)
    text(ax, (x + STAGE_W / 2, STAGE_TOP + 0.75), name, size=10.5, colour=WHITE,
         weight="bold")
    text(ax, (x + STAGE_W / 2, STAGE_TOP + 0.35), sub, size=8.2, colour=WHITE)
    if i < len(DESIGN_STAGES) - 1:
        arrow(ax, (x + STAGE_W, STAGE_TOP + 0.575), (x + STAGE_W + STAGE_GAP, STAGE_TOP + 0.575),
              colour=STRUCT, lw=1.6, shrink=0.5)
    y = STAGE_TOP - 0.35
    for change in changes:
        y = _change_box(ax, x, y, change)
    return y


def _design_key(ax, ly: float) -> None:
    """The three kinds of box, side by side at ``ly``."""
    box(ax, (0.3, ly - 0.25, 0.7, 0.5), fc=COLLECT_FC, ec=PROBE, radius=0.1)
    text(ax, (1.15, ly), "fixed when the corpus is collected: changing it means collecting "
         "again", size=8.8, ha="left", colour=SOFT)
    box(ax, (9.6, ly - 0.25, 0.7, 0.5), fc=WHITE, ec=RULE, radius=0.1)
    text(ax, (10.45, ly), "acts after collection", size=8.8, ha="left", colour=SOFT)
    box(ax, (14.0, ly - 0.25, 0.7, 0.5), fc=WHITE, ec=DEFECT, lw=1.5, ls=(0, (3, 2)),
        radius=0.1)
    text(ax, (14.85, ly), "came during the runs; the design sections do not describe it",
         size=8.8, ha="left", colour=SOFT)


def design_changes() -> None:
    """Gen-2's pipeline, each design change pinned under the stage where it acts."""
    W = 6 * 4.3 + 0.4
    H = 13.6
    fig, ax = canvas(W, H, scale=0.62, bottom=0.0)
    lowest = min([STAGE_TOP] + [_stage_column(ax, i, stage)
                                for i, stage in enumerate(DESIGN_STAGES)])
    text(ax, (0.3, H - 0.35), "Where each of gen-2's design changes acts", size=13,
         weight="bold", ha="left", va="top")
    ly = lowest - 0.55
    _design_key(ax, ly)
    bottom = ly - 0.5
    ax.set_ylim(bottom, H)
    fig.set_size_inches(W * 0.62, (H - bottom) * 0.62)
    save(fig, "diagram-design-changes")
