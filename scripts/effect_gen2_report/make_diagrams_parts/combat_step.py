"""Diagram 3: one combat damage step, and what a gen-2 combat record captures.

Drawn for the gen-2 record; its labels state that record's design.
"""

from __future__ import annotations

from chart_style import shade as tint
from matplotlib.patches import Circle, FancyBboxPatch

from make_diagrams_parts.primitives import (
    ABLATE,
    DEFECT,
    INK,
    MUTED,
    PANEL,
    RULE,
    SOFT,
    STRUCT,
    WHITE,
    arrow,
    badge,
    box,
    canvas,
    save,
    text,
    titled_box,
)


def _hatch_box(ax, rect, colour):
    """A box ``(x, y, w, h)`` whose fill is diagonal hatching: something the corpus lost."""
    patch = FancyBboxPatch(rect[:2], *rect[2:], boxstyle="round,pad=0,rounding_size=0.14",
                           fc="none", ec=colour, lw=0.0, hatch="////", zorder=3)
    patch.set_edgecolor(tint(colour, 0.22))
    ax.add_patch(patch)


#: The geometry of a combat step's two lanes: the first-strike lane's and the regular
#: lane's bottom edge, a lane's height, where the step begins, the first damage event, the
#: lanes' right end.
FIRST_Y, REGULAR_Y, LANE_H = 9.45, 5.6, 1.75
STEP_X0, FIRST_DAMAGE, END_X = 3.7, 6.85, 19.9


def _damage_lanes(ax) -> None:
    """One lane per damage step, each stage of the step a box along it."""
    # Each stage of a damage step: (x, width, title, detail).
    stages = [
        (4.0, 2.55, "damage\nassigned", "who deals how\nmuch to whom"),
        (6.85, 2.55, "damage\ndealt", "damage events,\nlife lost, poison"),
        (9.7, 2.55, "state-based\ndeaths", "lethal damage:\nthe creature dies"),
        (12.55, 4.5, "priority window", "combat-damage triggers\nand spells resolve, "
         "e.g. \"draw\na card\", the monarch's change"),
        (17.35, 2.55, "step ends", "Forge clears the\nassignment table"),
    ]
    lanes = [("first-strike\ndamage step", FIRST_Y), ("regular\ndamage step", REGULAR_Y)]
    text(ax, (0.3, 13.45), "One combat: a first-strike step, then a regular step",
         size=11.5, weight="bold", ha="left")
    text(ax, (0.3, 12.95), "the first-strike step happens only when an attacking or "
         "blocking creature has first strike or double strike; each step is its own "
         "combat record",
         size=8.6, colour=MUTED, ha="left")

    for name, y in lanes:
        box(ax, (0.3, y - 0.15, END_X - 0.3 + 0.2, LANE_H + 0.3), fc=PANEL, ec="none",
            radius=0.25, z=1)
        text(ax, (0.6, y + LANE_H / 2), name, size=10, weight="bold", ha="left",
             linespacing=1.2)
        for sx, sw, title, detail in stages:
            titled_box(ax, (sx, y + 0.12, sw, LANE_H - 0.24), (title.replace("\n", " "), detail),
                       pad=0.18, title_gap=0.3, body_gap=0.6, title_size=8.9, body_size=7.8,
                       linespacing=1.2, ec=RULE, lw=0.9, radius=0.14)
        for (sx, sw, *_), (nx, *_) in zip(stages, stages[1:]):
            arrow(ax, (sx + sw, y + LANE_H / 2), (nx, y + LANE_H / 2), colour=MUTED,
                  lw=1.0, head=7, shrink=0.5)
        # The step begins: the phase event, where a probe fork copies the game.
        ax.plot([STEP_X0, STEP_X0], [y - 0.05, y + LANE_H + 0.05], color=SOFT, lw=1.6,
                zorder=4, solid_capstyle="round")
    arrow(ax, (1.2, FIRST_Y - 0.2), (1.2, REGULAR_Y + LANE_H + 0.2), colour=MUTED, lw=1.2,
          head=8)
    text(ax, (1.4, (FIRST_Y + REGULAR_Y + LANE_H) / 2), "then", size=8.4, colour=MUTED,
         ha="left", style="italic")


def _record_extents(ax) -> None:
    """Where the gen-2 combat records of both steps start and stop, and the snapshots."""
    fy, ry = FIRST_Y, REGULAR_Y
    top = ry + LANE_H + 0.32
    ax.plot([FIRST_DAMAGE, FIRST_DAMAGE, END_X, END_X], [top - 0.12, top, top, top - 0.12],
            color=STRUCT, lw=2.0, zorder=5, solid_capstyle="round")
    text(ax, (FIRST_DAMAGE + 0.1, top + 0.3), "gen-2 combat record: every event until "
         "the phase changes", size=8.7, weight="bold", ha="left", colour=STRUCT)
    # Gen-3 stops the record where the stack starts.
    ax.plot([12.55, 12.55], [ry - 0.3, top + 0.1], color=ABLATE, lw=1.6, zorder=6,
            ls=(0, (3, 2)))
    text(ax, (12.7, ry - 0.3), "gen-3 ends the record at the first\nability to go on the stack",
         size=7.9, colour=ABLATE, ha="left", va="top", linespacing=1.2, weight="bold")

    # Snapshots: gen-2 takes it at the first damage event; the gen-3 draft moves it.
    for y in (ry, fy):
        ax.plot([FIRST_DAMAGE, FIRST_DAMAGE], [y - 0.1, y + LANE_H + 0.1], color=STRUCT,
                lw=2.0, zorder=6, solid_capstyle="round")
    text(ax, (FIRST_DAMAGE + 0.42, ry - 0.42), "gen-2 snapshot, at the\nstep's first damage "
         "event", size=7.9, colour=STRUCT, weight="bold", ha="left", va="top",
         linespacing=1.2)
    ax.plot([STEP_X0 + 0.06, STEP_X0 + 0.06], [ry - 0.1, ry + LANE_H + 0.1], color=ABLATE,
            lw=1.6, zorder=6, ls=(0, (3, 2)))
    text(ax, (STEP_X0 + 0.06, ry - 0.3), "step begins; the gen-3\ndraft's snapshot",
         size=7.9, colour=ABLATE, weight="bold", ha="left", va="top", linespacing=1.2)

    # The first-strike step: what reached a gen-2 record.
    _hatch_box(ax, (6.85, fy + 0.12, 5.4, LANE_H - 0.24), DEFECT)
    ftop = fy + LANE_H + 0.32
    ax.plot([FIRST_DAMAGE, FIRST_DAMAGE, END_X, END_X],
            [ftop - 0.12, ftop, ftop, ftop - 0.12], color=DEFECT, lw=2.0, zorder=5,
            ls=(0, (4, 2)))
    text(ax, (FIRST_DAMAGE + 0.1, ftop + 0.3), "gen-2: a record only when a player was "
         "hit, holding that damage alone; the hatched parts reached no record", size=8.7,
         weight="bold", ha="left", colour=DEFECT)

    # Defect badges, placed where each defect lives.
    badge(ax, (9.55, fy + LANE_H + 0.05), "1", colour=DEFECT)
    badge(ax, (6.55, ry + LANE_H - 0.05), "2", colour=DEFECT)
    badge(ax, (FIRST_DAMAGE + 0.35, ry + 0.2), "3", colour=DEFECT)
    badge(ax, (16.85, ry + LANE_H - 0.05), "4", colour=DEFECT)
    badge(ax, (FIRST_DAMAGE + 0.17, ry - 0.62), "5", colour=DEFECT, r=0.22, size=8.5)


def _record_contents(ax) -> None:
    """What a combat record holds."""
    fy, ry = FIRST_Y, REGULAR_Y
    cx, cw = 20.55, 3.65
    box(ax, (cx, ry - 0.15, cw, fy + LANE_H + 0.15 - ry + 0.15), fc=WHITE, ec=STRUCT, lw=1.2)
    text(ax, (cx + 0.25, fy + LANE_H - 0.25), "a combat record", size=10, weight="bold",
         ha="left")
    text(ax, (cx + 0.25, fy + LANE_H - 0.65), "one damage step", size=8.3, colour=MUTED,
         ha="left")
    items = [
        "the board snapshot",
        "attackers and blocks",
        "each creature's assigned\ndamage: targets, total",
        "the step: first strike\nor regular",
        "the step's events",
    ]
    yy = fy + LANE_H - 1.2
    for item in items:
        ax.add_patch(Circle((cx + 0.35, yy), 0.07, fc=STRUCT, ec="none", zorder=5))
        text(ax, (cx + 0.6, yy + 0.15), item, size=8.4, colour=SOFT, ha="left", va="top",
             linespacing=1.2)
        yy -= 0.85 if "\n" in item else 0.5
    text(ax, (cx + 0.25, yy - 0.05), "No line acts, so [ACT]\nis empty. The model\n"
         "predicts what this step\nalone does to every\ncard and player.", size=8.3,
         colour=INK, ha="left", va="top", linespacing=1.25)


def _defect_list(ax) -> None:
    """The collector defects of the gen-2 corpus, each beside what gen-3 collects instead."""
    ly = 3.15
    text(ax, (0.3, ly + 0.35), "Collector defects in the gen-2 corpus", size=10,
         weight="bold", ha="left", colour=DEFECT)
    text(ax, (11.3, ly + 0.35), "what gen-3 collects instead", size=10, weight="bold",
         ha="left", colour=ABLATE)
    rows = [
        ("1", "Forge's first-strike step went unrecognised: creature damage, life "
         "changes and deaths reached no\nrecord, and the corpus repair dropped every "
         "blocked first-strike fight", "the first-strike step, whole"),
        ("2", "a double striker's second assignment is missing: the collector assumed "
         "one table per combat", "each step's own assignment, as the players made it"),
        ("3", "the assignment was read after prevention began rewriting it: a prevented "
         "hit could show less", "that assignment, copied before prevention rewrites it"),
        ("4", "draws, tokens, discards, mills and monarch changes from the window are "
         "filed into the combat record", "the record ends at the first ability on the stack"),
        ("5", "the snapshot is taken at the first damage event, so the creature hit "
         "first already shows it", "the gen-3 draft: a snapshot at the step's start"),
    ]
    yy = ly - 0.3
    for label, body, fix in rows:
        badge(ax, (0.6, yy - (0.17 if "\n" in body else 0)), label, colour=DEFECT, r=0.22,
              size=8.5)
        text(ax, (1.05, yy), body, size=8.3, colour=SOFT, ha="left", va="top" if "\n"
             in body else "center", linespacing=1.25)
        text(ax, (11.3, yy), fix, size=8.3, colour=ABLATE, ha="left", va="center")
        yy -= 0.95 if "\n" in body else 0.55


def combat_step() -> None:
    W, H = 24.4, 14.0
    fig, ax = canvas(W, H, scale=0.56, bottom=-0.05)
    _damage_lanes(ax)
    _record_extents(ax)
    _record_contents(ax)
    _defect_list(ax)
    save(fig, "diagram-combat-step")
