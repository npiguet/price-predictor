"""Diagram 4: what the encoder reads, gen-1 against gen-2.

Drawn for the gen-2 record; its labels state that record's design.
"""

from __future__ import annotations

from chart_style import shade as tint
from matplotlib.patches import FancyBboxPatch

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
    box,
    canvas,
    save,
    text,
)

# Ajani's Pridemate, the gen-2 record's own example, exactly as Forge's script
# (cardsfolder/a/ajanis_pridemate.txt) and the two sidecars spell it. The
# converter renders a trait's parameters in key order, which is why the encoded
# texts differ in order from the script.
PRIDEMATE_SCRIPT = [
    "T:Mode$ LifeGained | ValidPlayer$ You | TriggerZones$ Battlefield |",
    "  Execute$ TrigPutCounter | TriggerDescription$ Whenever you gain life,",
    "  put a +1/+1 counter on CARDNAME.",
    "SVar:TrigPutCounter:DB$ PutCounter | Defined$ Self | CounterType$ P1P1 |",
    "  CounterNum$ 1",
]
PRIDEMATE_ROOT_GEN1 = [
    "Execute$ TrigPutCounter | Mode$ LifeGained |",
    "TriggerDescription$ Whenever you gain life, put",
    "a +1/+1 counter on CARDNAME. | TriggerZones$",
    "Battlefield | ValidPlayer$ You",
]
PRIDEMATE_ROOT_GEN2 = [
    "Execute$ SV1 | Mode$ LifeGained |",
    "TriggerDescription$ Whenever you gain life, put",
    "a +1/+1 counter on CARDNAME. | TriggerZones$",
    "Battlefield | ValidPlayer$ You",
]
PRIDEMATE_EFFECT_GEN2 = [
    "SV1: CounterNum$ 1 | CounterType$ P1P1 |",
    "DB$ PutCounter | Defined$ Self",
]
# Inspiring Overseer's trigger, from its gen-2 sidecar: a chain of three segments.
OVERSEER_GEN2 = [
    ["Destination$ Battlefield | Execute$ SV1 |", "Mode$ ChangesZone | TriggerDescription$",
     "When CARDNAME enters, you gain 1 life", "and draw a card. | ValidCard$ Card.Self"],
    ["SV1: DB$ GainLife | LifeAmount$ 1 |", "SubAbility$ SV2"],
    ["SV2: DB$ Draw"],
]
# Barbed Lightning, from its gen-2 sidecar: the root line and one line per mode.
CHARM_GEN2 = [
    ("spell", ["Choices$ SV1,SV2 | SP$ Charm"]),
    ("option 1", ["SV1: DB$ DealDamage | NumDmg$ 3 |", "SpellDescription$ CARDNAME deals 3",
                  "damage to target creature. |", "ValidTgts$ Creature"]),
    ("option 2", ["SV1: DB$ DealDamage | NumDmg$ 3 |", "SpellDescription$ CARDNAME deals 3",
                  "damage to target player or", "planeswalker. | TgtPrompt$ Select",
                  "target player or planeswalker |", "ValidTgts$ Player,Planeswalker"]),
]


class Mono:
    """Monospaced lines laid out on a canvas, with any substring highlightable."""
    def __init__(self, fig, ax, size: float):
        self.ax, self.size = ax, size
        probe = ax.text(0, 0, "M" * 40, fontsize=size, family="monospace")
        renderer = fig.canvas.get_renderer()
        extent = probe.get_window_extent(renderer).transformed(ax.transData.inverted())
        probe.remove()
        self.char = extent.width / 40
        self.line = extent.height * 1.32

    def block(self, xy_top, lines, marks=()):
        """Draw ``lines`` from ``xy_top``'s y down; ``marks`` are (substring, colour) pairs."""
        x, y_top = xy_top
        for i, line in enumerate(lines):
            y = y_top - (i + 0.5) * self.line
            for word, mark in marks:
                start = line.find(word)
                while start >= 0:
                    self.ax.add_patch(FancyBboxPatch(
                        (x + start * self.char - 0.03, y - self.line * 0.36),
                        len(word) * self.char + 0.06, self.line * 0.72,
                        boxstyle="round,pad=0,rounding_size=0.06",
                        fc=tint(mark, 0.2), ec="none", zorder=5))
                    start = line.find(word, start + 1)
            text(self.ax, (x, y), line, size=self.size, colour=INK, ha="left", mono=True)
        return len(lines) * self.line

    def width(self, lines) -> float:
        return max(len(line) for line in lines) * self.char

    def segment(self, xy_top, lines, **style):
        """A rounded box around a block of monospaced lines, its top-left corner at
        ``xy_top``; ``style`` gives its ``fc`` and ``ec``, and may set ``marks``, ``ls``
        and ``pad``. Returns its width and height."""
        o = {"marks": (), "ls": "-", "pad": 0.22, **style}
        x, y_top = xy_top
        pad = o["pad"]
        h = len(lines) * self.line + 2 * pad
        w = self.width(lines) + 2 * pad
        box(self.ax, (x, y_top - h, w, h), fc=o["fc"], ec=o["ec"], lw=1.1, ls=o["ls"],
            radius=0.14)
        self.block((x + pad, y_top - pad), lines, marks=o["marks"])
        return w, h


def _seg_chip(ax, xy):
    x, y = xy
    box(ax, (x - 0.42, y - 0.17, 0.84, 0.34), fc=STRUCT, ec=STRUCT, radius=0.1, z=6)
    text(ax, (x, y), "[SEG]", size=7.6, colour=WHITE, weight="bold", mono=True, z=7)


def _pridemate_script_and_encodings(ax, mono: Mono) -> tuple[float, float, float]:
    """The Forge script of Ajani's Pridemate, then what gen-1 and gen-2 encode of it;
    returns the x of the two columns and the lowest y the
    chain drawn in the second reaches."""
    root_fc, effect_fc, label = WHITE, tint(STRUCT, 0.07), ABLATE
    text(ax, (0.3, 17.1), "Ajani's Pridemate in Forge's script: a trigger line and the "
         "SVar its Execute$ names", size=10.5, weight="bold", ha="left")
    sw, sh = mono.segment((0.3, 16.75), PRIDEMATE_SCRIPT, fc=PANEL, ec="none",
                      marks=[("TrigPutCounter", MUTED)], pad=0.3)
    text(ax, (0.3 + sw + 0.35, 16.75 - 0.3 - 1.4 * mono.line), "the trigger: when it "
         "fires, and\nthe label of the ability it executes", size=8.3, colour=SOFT,
         ha="left", va="center", linespacing=1.25)
    text(ax, (0.3 + sw + 0.35, 16.75 - 0.3 - 4.0 * mono.line), "the SVar that label "
         "names: the\neffect, which puts the counter", size=8.3, colour=SOFT, ha="left",
         va="center", linespacing=1.25)

    top = 16.75 - sh - 0.75
    gx1, gx2 = 0.3, 12.35
    text(ax, (gx1, top), "gen-1 encodes the root line only", size=10.3, weight="bold",
         ha="left")
    text(ax, (gx2, top), "gen-2 encodes the whole chain, in resolution order", size=10.3,
         weight="bold", ha="left")
    y = top - 0.4
    w1, h1 = mono.segment((gx1, y), PRIDEMATE_ROOT_GEN1, fc=root_fc, ec=STRUCT,
                      marks=[("TrigPutCounter", MUTED)])
    ghost_y = y - h1 - 0.45
    w_ghost, h_ghost = mono.segment((gx1, ghost_y), ["DB$ PutCounter | Defined$ Self | "
                                "CounterType$ P1P1 | CounterNum$ 1"], fc=WHITE, ec=DEFECT,
                                ls=(0, (3, 2)))
    text(ax, (gx1 + w_ghost + 0.25, ghost_y - h_ghost / 2), "not in the text: the counter\n"
         "type and count reach the\nmodel only as the English\nof the description", size=8.2,
         colour=DEFECT, ha="left", va="center", linespacing=1.25)
    ax.plot([gx1 + 0.2, gx1 + w_ghost - 0.2], [ghost_y - h_ghost / 2] * 2,
            color=tint(DEFECT, 0.6), lw=1.0, zorder=7)

    w2, h2 = mono.segment((gx2, y), PRIDEMATE_ROOT_GEN2, fc=root_fc, ec=STRUCT,
                      marks=[("SV1", label)])
    chip_y = y - h2 - 0.3
    _seg_chip(ax, (gx2 + 0.75, chip_y))
    w3, h3 = mono.segment((gx2, chip_y - 0.3), PRIDEMATE_EFFECT_GEN2, fc=effect_fc,
                      ec=STRUCT, marks=[("SV1", label)])
    note_x = gx2 + max(w2, w3) + 0.3
    text(ax, (note_x, y - 0.25), "root segment:\nthe trigger", size=8.2, colour=SOFT,
         ha="left", va="top", linespacing=1.25)
    text(ax, (note_x, chip_y - 0.3 - h3 / 2), "the effect, opened\nby its label", size=8.2,
         colour=SOFT, ha="left", va="center", linespacing=1.25)
    text(ax, (gx2, chip_y - 0.3 - h3 - 0.45), "TrigPutCounter is renamed SV1: chain "
         "labels are numbered SV1, SV2, …\nby first appearance, restarting on every "
         "line, so a reference and the segment\nit names still match while the "
         "author's name for it is dropped.", size=8.2, colour=label, ha="left",
         va="top", linespacing=1.3)
    return gx1, gx2, min(ghost_y - h_ghost, chip_y - 0.3 - h3 - 1.35)


def _inset_chain(ax, small: Mono, gx1: float, iy: float) -> None:
    """The bottom-left inset: a sub-ability chain."""
    root_fc, effect_fc, label = WHITE, tint(STRUCT, 0.07), ABLATE
    text(ax, (gx1, iy - 0.15), "A SubAbility$ adds a segment: Inspiring Overseer, gen-2",
         size=9.8, weight="bold", ha="left")
    yy = iy - 0.6
    for k, seg in enumerate(OVERSEER_GEN2):
        w, h = small.segment((gx1, yy), seg, fc=root_fc if k == 0 else effect_fc,
                        ec=STRUCT, marks=[("SV1", label), ("SV2", label)], pad=0.18)
        yy -= h
        if k < len(OVERSEER_GEN2) - 1:
            _seg_chip(ax, (gx1 + 0.75, yy - 0.27))
            yy -= 0.54
    text(ax, (gx1 + 5.3, iy - 1.55 - small.line * 4), "trigger, then the\nExecute$ effect, "
         "then\nits SubAbility$", size=8.2, colour=SOFT, ha="left", va="top",
         linespacing=1.25)


def _inset_charm(ax, small: Mono, gx2: float, iy: float) -> None:
    """The bottom-right inset: a charm's modes, each its own line and its own e."""
    root_fc, effect_fc, label = WHITE, tint(STRUCT, 0.07), ABLATE
    text(ax, (gx2, iy - 0.15), "A charm: each mode its own line, its own e — Barbed "
         "Lightning, gen-2", size=9.8, weight="bold", ha="left")
    yy = iy - 0.6
    for name, seg in CHARM_GEN2:
        w, h = small.segment((gx2 + 1.5, yy), seg, fc=root_fc if name == "spell"
                        else effect_fc, ec=STRUCT, marks=[("SV1", label), ("SV2", label)],
                        pad=0.18)
        text(ax, (gx2 + 1.3, yy - h / 2), name, size=8.4, colour=SOFT, ha="right",
             weight="bold")
        ex_x = gx2 + 1.5 + w + 0.25
        arrow(ax, (ex_x, yy - h / 2), (ex_x + 0.6, yy - h / 2), colour=MUTED, lw=1.0,
              head=7, shrink=0)
        box(ax, (ex_x + 0.65, yy - h / 2 - 0.25, 0.55, 0.5), fc=tint(STRUCT, 0.16),
            ec=STRUCT, lw=1.0, radius=0.1)
        text(ax, (ex_x + 0.925, yy - h / 2), "e", size=10.5, style="italic",
             weight="bold")
        yy -= h + 0.25
    text(ax, (gx2 + 1.5, yy - 0.05), "The root line keeps only its own segment, the choice. "
         "Each mode's line\nopens with SV1, because the numbering restarts on every "
         "line.",
         size=8.2, colour=label, ha="left", va="top", linespacing=1.3)


def encoder_reads() -> None:
    W, H = 24.0, 17.6
    fig, ax = canvas(W, H, scale=0.56, bottom=2.4)
    mono = Mono(fig, ax, 8.6)
    small = Mono(fig, ax, 7.9)
    gx1, gx2, lowest = _pridemate_script_and_encodings(ax, mono)
    iy = lowest - 0.8
    ax.plot([0.3, W - 0.3], [iy + 0.35, iy + 0.35], color=RULE, lw=1.0)
    _inset_chain(ax, small, gx1, iy)
    _inset_charm(ax, small, gx2, iy)
    save(fig, "diagram-encoder-reads")
