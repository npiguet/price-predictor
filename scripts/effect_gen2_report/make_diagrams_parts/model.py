"""Diagram 1: the model, and where each probe reads it.

Drawn for the gen-2 record and the knowledge-probes record; its labels state each
record's design.
"""

from __future__ import annotations

from chart_style import WIDTH_COLOUR
from chart_style import shade as tint
from lineage import WIDTHS
from matplotlib.patches import FancyBboxPatch

from make_diagrams_parts.primitives import (
    ABLATE,
    DEFECT,
    MUTED,
    PANEL,
    RULE,
    SOFT,
    STRUCT,
    TRAIN_ONLY,
    WHITE,
    arrow,
    badge,
    box,
    canvas,
    save,
    tag,
    text,
    titled_box,
)


def _slot(ax, rect, label: tuple[str, str | None], **style):
    """One token of the trunk's input, ``label`` its ``(name, body)``: a bold name and,
    below it, what it holds; ``style`` sets the box's ``fc``, ``ec`` and ``lw``."""
    x, y, w, h = rect
    label, body = label
    box(ax, rect, **{"fc": PANEL, "ec": STRUCT, "lw": 1.0, **style}, radius=0.16)
    if body is None:
        text(ax, (x + w / 2, y + h / 2), label, size=12, weight="bold", style="italic")
        return
    text(ax, (x + w / 2, y + h - 0.36), label, size=9.3, weight="bold", mono=True)
    text(ax, (x + w / 2, y + h - 0.68), body, size=8.1, colour=SOFT, va="top",
         linespacing=1.28)


#: The width bars' spacing, and their length per unit of width.
WIDTH_BAR_STEP, WIDTH_BAR_UNIT = 0.3, 0.0115


def _width_bars(ax, x, y):
    """Three bars, one per width of ``e``, each as long as its width."""
    for i, width in enumerate(WIDTHS):
        yy = y - i * WIDTH_BAR_STEP
        ax.add_patch(FancyBboxPatch((x, yy), width * WIDTH_BAR_UNIT, 0.17,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=WIDTH_COLOUR[width], ec="none", zorder=5))
        text(ax, (x + width * WIDTH_BAR_UNIT + 0.12, yy + 0.08), str(width), size=8.3,
             colour=SOFT, ha="left")


#: The trunk's input slots: the bottom edge and the height of the row.
SLOT_Y, SLOT_H = 7.95, 1.9
#: The colour of the arrows that carry each line's e into the trunk.
E_FEED = tint(STRUCT, 0.6)
DASHED = (0, (4, 2.5))


def _encoder_row(ax) -> tuple[float, float, float, float]:
    """Script → tokenizer → encoder → e, the training-only parts beside it; returns the
    noise box's ``(x, width, y, height)``."""
    ty = 14.3
    box(ax, (0.3, ty - 0.95, 5.0, 1.9), fc=PANEL, ec="none")
    text(ax, (2.8, ty + 0.55), "an ability's Forge script", size=10.3, weight="bold")
    text(ax, (2.8, ty - 0.12), "SP$ DealDamage | NumDmg$ 3\n| ValidTgts$ Creature",
         size=8.8, mono=True, colour=SOFT, linespacing=1.35)
    text(ax, (2.8, ty - 1.25), "gen-2 reads the whole chain, joined by [SEG]", size=8.2,
         colour=MUTED, style="italic")
    badge(ax, (5.3, ty + 0.95), "1o")

    box(ax, (6.1, ty - 0.7, 2.7, 1.4), ec=STRUCT, lw=1.2)
    text(ax, (7.45, ty + 0.25), "tokenizer", size=10.3, weight="bold")
    text(ax, (7.45, ty - 0.27), "word, role and\nnumber of each token", size=8.1,
         colour=SOFT, linespacing=1.25)

    box(ax, (9.6, ty - 0.95, 3.6, 1.9), fc=tint(STRUCT, 0.10), ec=STRUCT, lw=1.3)
    text(ax, (11.4, ty + 0.4), "ability encoder", size=10.3, weight="bold")
    text(ax, (11.4, ty - 0.32), "transformer, 4 layers,\nwidth 256, pooled at [CLS]",
         size=8.1, colour=SOFT, linespacing=1.25)

    ex = 14.1
    text(ax, (ex, ty + 0.62), "e", size=17, weight="bold", style="italic", ha="left")
    text(ax, (ex + 0.5, ty + 0.58), "one vector per ability line", size=8.3, colour=MUTED,
         ha="left")
    _width_bars(ax, ex, ty + 0.0)
    badge(ax, (ex + 3.95, ty + 0.25), "1")
    badge(ax, (ex + 4.62, ty + 0.25), "1w")

    arrow(ax, (5.3, ty), (6.1, ty))
    arrow(ax, (8.8, ty), (9.6, ty))
    arrow(ax, (13.2, ty), (13.95, ty))

    # The MLM head reads the encoder's token outputs, not e.
    box(ax, (9.6, 11.15, 3.6, 1.15), ec=TRAIN_ONLY, ls=DASHED, lw=1.1)
    text(ax, (11.4, 11.95), "MLM head", size=9.2, weight="bold")
    text(ax, (11.4, 11.5), "masked words, from the\nencoder's token outputs", size=7.9,
         colour=SOFT, linespacing=1.2)
    arrow(ax, (11.4, ty - 0.95), (11.4, 12.3), colour=TRAIN_ONLY, ls=(0, (3, 2)))

    # Noise sits on the way from e to everything that reads it in training.
    nx, nw, ny, nh = 14.1, 3.6, 11.15, 1.15
    box(ax, (nx, ny, nw, nh), ec=TRAIN_ONLY, ls=DASHED, lw=1.1)
    text(ax, (nx + nw / 2, ny + 0.8), "+ Gaussian noise", size=9.2, weight="bold")
    text(ax, (nx + nw / 2, ny + 0.36), "covariance r²Σ of e itself", size=7.9,
         colour=SOFT)
    arrow(ax, (ex + 1.0, ty - 0.82), (ex + 1.0, ny + nh), colour=SOFT)

    hx, hw, hy, hh = 18.55, 5.35, 10.75, 1.95
    box(ax, (hx, hy, hw, hh), ec=TRAIN_ONLY, ls=DASHED, lw=1.1)
    text(ax, (hx + 0.22, hy + hh - 0.33), "heads that read e alone", size=9.2,
         weight="bold", ha="left")
    for i, (name, what) in enumerate([
        ("value", "amounts and costs the script states"),
        ("API type", "the script's effect, e.g. DealDamage"),
        ("parameter keys", "which keys the script sets"),
    ]):
        yy = hy + hh - 0.78 - i * 0.4
        text(ax, (hx + 0.22, yy), name, size=8.1, weight="bold", ha="left", colour=SOFT)
        text(ax, (hx + 1.75, yy), what, size=8.1, ha="left", colour=SOFT)
    arrow(ax, (nx + nw, ny + nh / 2), (hx, ny + nh / 2), colour=TRAIN_ONLY)
    tag(ax, (hx + hw, hy + hh + 0.32), "dashed: training only", colour=TRAIN_ONLY, ha="right")
    return nx, nw, ny, nh


def _trunk_input(ax) -> list[tuple[float, float]]:
    """The slots the trunk reads, and the blocks of objects; returns the ``(x, width)`` of
    each ability slot of the object block."""
    sy, sh = SLOT_Y, SLOT_H
    text(ax, (0.3, 11.35), "trunk input: one token per slot", size=10.3,
         weight="bold", ha="left")
    badge(ax, (0.3, sy + sh), "0")
    _slot(ax, (0.3, sy, 2.0, sh), ("[GLOBAL]", "turn, phase,\nstep, kind of\nrecord"))
    _slot(ax, (2.45, sy, 2.55, sh), ("[ACT]", "acting line's e\n+ X, targets,\nmodes, "
          "outcome;\nempty in combat"), fc=WHITE, lw=1.4)
    _slot(ax, (5.15, sy, 1.9, sh), ("[PLAYER]", "life, cards,\nmana by\ncolour"))
    _slot(ax, (7.2, sy, 1.9, sh), ("[PLAYER]", "life, cards,\nmana by\ncolour"))
    # One object's block: [CARD], then one slot per spell or activated line.
    bx0, bx1 = 9.25, 13.55
    box(ax, (bx0 - 0.1, sy - 1.55, bx1 - bx0 + 0.2, sh + 1.65), fc=tint(STRUCT, 0.05),
        ec=RULE, lw=0.9, radius=0.22, z=1)
    _slot(ax, (bx0, sy, 2.2, sh), ("[CARD]", "types, P/T,\ndamage, keyword\nflags, "
          "combat"))
    e_slots = [(11.6, 0.9), (12.6, 0.9)]
    for x, w in e_slots:
        _slot(ax, (x, sy, w, sh), ("e", None), fc=tint(STRUCT, 0.16))
    text(ax, (bx0 + 0.08, sy - 0.18), "one block per object in the snapshot:\n[CARD], "
         "then the e of each spell or\nactivated line it prints or an\nattachment "
         "grants it", size=8.0, colour=SOFT, ha="left", va="top", linespacing=1.27)
    # The ability kinds a block never holds.
    gx = 13.85
    for i, kind in enumerate(("static", "trigger", "replace-\nment")):
        x = gx + i * 0.95
        box(ax, (x, sy + 0.2, 0.85, sh - 0.4), fc=WHITE, ec=DEFECT, ls=(0, (2, 1.6)),
            lw=1.0, radius=0.12)
        text(ax, (x + 0.425, sy + sh - 0.48), "×", size=12, colour=DEFECT, weight="bold")
        text(ax, (x + 0.425, sy + sh / 2 - 0.3), kind, size=7.6, colour=DEFECT,
             rotation=90, linespacing=1.0)
    text(ax, (gx, sy - 0.18), "never in a block: the\nmodel sees a static,\ntrigger or "
         "replacement\nonly through what it\nhas done to the board", size=8.0,
         colour=DEFECT, ha="left", va="top", linespacing=1.27)
    return e_slots


def _e_bus(ax, noise: tuple, e_slots: list[tuple[float, float]]) -> None:
    """The e bus: from the noise, down to [ACT] and into every ability slot."""
    nx, nw, ny, _ = noise
    bus_y = 10.55
    ax.plot([nx + nw / 2, nx + nw / 2, 3.72], [ny, bus_y, bus_y], color=E_FEED, lw=1.3,
            zorder=3, solid_joinstyle="round")
    for x in (3.72, *(x + w / 2 for x, w in e_slots)):
        arrow(ax, (x, bus_y), (x, SLOT_Y + SLOT_H), colour=E_FEED, lw=1.3, head=8, shrink=0)
    text(ax, (4.0, bus_y + 0.22), "each line's e: the acting line's into [ACT], each "
         "object's own lines into its block", size=8.1, colour=MUTED, ha="left", style="italic")


def _trunk_and_heads(ax) -> None:
    """The trunk under the slots, and the output heads under the trunk."""
    tr_y, tr_h = 4.75, 1.15
    box(ax, (0.3, tr_y, 13.25, tr_h), fc=tint(STRUCT, 0.10), ec=STRUCT, lw=1.3)
    text(ax, (6.93, tr_y + tr_h / 2), "trunk: transformer, 6 layers, width 256 — "
         "every slot attends to every other", size=10.2, weight="bold")
    for x in (1.3, 3.72, 6.1, 8.15):
        arrow(ax, (x, SLOT_Y), (x, tr_y + tr_h), colour=E_FEED, lw=1.1, head=7, shrink=1)
    arrow(ax, (12.4, SLOT_Y - 1.45), (12.4, tr_y + tr_h), colour=E_FEED, lw=1.1, head=7,
          shrink=1)
    badge(ax, (13.55, tr_y + tr_h / 2), "2")

    oy, oh = 1.55, 2.4
    heads = [
        (0.3, 3.55, "created-objects head", "at [GLOBAL]: the tokens\nand cards the "
         "ability\nmakes"),
        (4.05, 3.85, "verdict head", "at [ACT]: can play,\naffordable, has a legal\n"
         "target, cost paid,\ntrigger fired"),
        (8.1, 5.45, "per-entity head", "at every [CARD] and [PLAYER]:\naffected? then "
         "how: died or\nmoved, damage taken, P/T,\ncounters, keywords, life, cards\n"
         "drawn; a legal target, may\nattack, may block"),
    ]
    for x, w, title, body in heads:
        titled_box(ax, (x, oy, w, oh), (title, body), ec=STRUCT, lw=1.1)
        arrow(ax, (x + w / 2, tr_y), (x + w / 2, oy + oh), colour=STRUCT, lw=1.1, head=8,
              shrink=1)
    badge(ax, (13.55, oy + oh), "3")


def _read_out_ladder(ax) -> None:
    """The side panel: the read-out ladder and the ablation."""
    px, py, pw, ph = 17.1, 1.55, 6.8, 8.95
    box(ax, (px, py, pw, ph), fc=PANEL, ec="none")
    text(ax, (px + 0.3, py + ph - 0.45), "Read-out ladder", size=11, weight="bold",
         ha="left")
    text(ax, (px + 0.3, py + ph - 0.85), "a small probe fitted to each input; rung 3 is "
         "the\nmodel's own answer", size=8.1, colour=MUTED, ha="left", va="top",
         linespacing=1.25)
    rungs = [
        ("0", "the trunk's input features,\nevery e zeroed"),
        ("1", "rung 0 + the acting e and the target's\npooled e (a partner's too), no trunk"),
        ("1w", "rung 1 with each e swapped for a\nfixed random vector of its width"),
        ("1o", "rung 0 + the true values the\nscript states (the oracle)"),
        ("2", "the trunk's output at [ACT] or\nat the target's [CARD] slot"),
        ("3", "the model's own prediction"),
    ]
    yy = py + ph - 1.8
    for label, body in rungs:
        badge(ax, (px + 0.6, yy), label, r=0.25, size=8.8)
        text(ax, (px + 1.1, yy), body, size=8.4, colour=SOFT, ha="left", linespacing=1.25)
        yy -= 0.66 if "\n" in body else 0.5
    text(ax, (px + 0.3, yy - 0.05), "e's share = (rung 1 − rung 0) / (rung 3 − rung 0)",
         size=8.6, weight="bold", ha="left")

    yy -= 0.7
    text(ax, (px + 0.3, yy), "Ablation", size=11, weight="bold", ha="left")
    text(ax, (px + 0.3, yy - 0.3), "in the frozen model, swap e for noise, its API\ntype's "
         "mean or the nearest other text's e:", size=8.1,
         colour=MUTED, ha="left", va="top", linespacing=1.25)
    mini = [("every slot", {1, 5, 6}), ("[ACT] only", {1}), ("card slots only", {5, 6})]
    cells = (("game", 0.55), ("act", 0.55), ("pl.", 0.45), ("pl.", 0.45),
             ("card", 0.55), ("e", 0.3), ("e", 0.3))
    yy -= 1.15
    xx = px + 0.35
    for name, w in cells:
        text(ax, (xx + w / 2, yy), name, size=7.2, colour=MUTED)
        xx += w + 0.07
    yy -= 0.4
    for name, hit in mini:
        xx = px + 0.35
        for j, (_, w) in enumerate(cells):
            on = j in hit
            box(ax, (xx, yy - 0.15, w, 0.3), fc=ABLATE if on else WHITE,
                ec=ABLATE if on else RULE, lw=0.8, radius=0.06, z=5)
            xx += w + 0.07
        text(ax, (xx + 0.15, yy), name, size=8.4, colour=SOFT, ha="left")
        yy -= 0.42


def model_and_probes() -> None:
    W, H = 24.2, 16.3
    fig, ax = canvas(W, H, scale=0.56, bottom=1.45)
    noise = _encoder_row(ax)
    e_slots = _trunk_input(ax)
    _e_bus(ax, noise, e_slots)
    _trunk_and_heads(ax)
    _read_out_ladder(ax)
    save(fig, "diagram-model-and-probes")
