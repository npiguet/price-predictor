"""Diagram 2: the validation strata, and how a whole game is assigned to one.

Drawn for the gen-2 record and the knowledge-probes record; its labels state each
record's design.
"""

from __future__ import annotations

from chart_style import shade as tint
from matplotlib.patches import Circle, FancyBboxPatch

from make_diagrams_parts.primitives import (
    ABLATE,
    MUTED,
    PANEL,
    PROBE,
    RULE,
    SOFT,
    STRUCT,
    WHITE,
    arrow,
    box,
    canvas,
    save,
    text,
    titled_box,
)

#: A game tile's size.
TILE_W, TILE_H = 0.62, 0.44


def _game_tile(ax, xy, dest: str | None):
    """One game: a tile of record dots, outlined by the stratum it goes to."""
    x, y = xy
    w, h = TILE_W, TILE_H
    colour = {"card": PROBE, "game": ABLATE}.get(dest, RULE)
    box(ax, (x, y, w, h), fc=WHITE, ec=colour, lw=1.3 if dest else 0.8, radius=0.08, z=3)
    for i in range(3):
        dot = PROBE if dest == "card" and i == 1 else tint(STRUCT, 0.35)
        ax.add_patch(Circle((x + 0.15 + i * 0.16, y + h / 2), 0.055, fc=dot, ec="none",
                            zorder=4))


#: The destination of a whole game, by stratum.
STRATUM = {"card": PROBE, "game": ABLATE, "train": STRUCT}


def _corpus_grid(ax) -> None:
    """The corpus as one tile per game, each outlined by the stratum it goes to."""
    text(ax, (0.3, 11.95), "the corpus, one tile per game", size=10.5, weight="bold",
         ha="left")
    text(ax, (0.3, 11.5), "each dot a record; a rose dot names a held-out card",
         size=8.3, colour=MUTED, ha="left")
    where = {(0, 2): "card", (1, 4): "card", (3, 1): "card", (4, 5): "card",
             (6, 3): "card", (2, 0): "game", (5, 2): "game"}
    for r in range(8):
        for c in range(6):
            _game_tile(ax, (0.3 + c * 0.74, 10.4 - r * 0.6), where.get((r, c)))
    text(ax, (0.3, 5.95), "outline: rose, the card-disjoint stratum;\nviolet, hashed to the "
         "game-disjoint one", size=8.3, colour=MUTED, ha="left", va="top", linespacing=1.3)
    text(ax, (0.3, 5.0), "Held-out texts are picked by a hash of each\ntext's masked "
         "template; a card carrying one\nis a held-out card. Training games are "
         "played\nwithout any held-out card, and a separate\ncollection plays them.",
         size=8.3, colour=SOFT, ha="left", va="top", linespacing=1.3)


def _stratum_questions(ax) -> tuple[tuple, tuple]:
    """The two questions asked of a whole game; returns each one's ``(x, y, w, h)``."""
    def question(rect, body):
        x, y, w, h = rect
        box(ax, rect, fc=PANEL, ec=STRUCT, lw=1.1, radius=0.3)
        text(ax, (x + w / 2, y + h / 2), body, size=9.0, linespacing=1.3)

    q1 = (5.9, 9.4, 4.3, 1.75)
    q2 = (5.9, 6.0, 4.3, 1.75)
    question(q1, "does any record of the game\nname a held-out card, acting\nor "
             "anywhere on the board?")
    question(q2, "does the game's id hash\ninto a small fixed share?")
    arrow(ax, (4.75, q1[1] + q1[3] / 2), (q1[0], q1[1] + q1[3] / 2), colour=SOFT)
    arrow(ax, (q1[0] + q1[2] / 2, q1[1]), (q2[0] + q2[2] / 2, q2[1] + q2[3]),
          colour=SOFT)
    text(ax, (q1[0] + q1[2] / 2 + 0.15, q1[1] - 0.6), "no", size=8.6, colour=MUTED,
         ha="left", weight="bold")
    return q1, q2


def _stratum_destinations(ax, column: tuple[float, float], questions: tuple) -> None:
    """The three destinations, in the column ``(x, width)``, each reached from one of the
    two questions."""
    dx, dw = column
    q1, q2 = questions
    dests = [
        ("card", 9.25, 2.05, "card-disjoint stratum",
         "games holding a held-out card, whose\nability texts the model never "
         "trained\non, in games it never trained on"),
        ("game", 5.85, 2.05, "game-disjoint stratum",
         "games whose ability texts the model\ntrained on, in games it never "
         "trained on"),
        ("train", 3.05, 1.35, "training", "every other game"),
    ]
    for key, y, dh, title, body in dests:
        colour = STRATUM[key]
        titled_box(ax, (dx, y, dw, dh), (title, body), pad=0.4, title_gap=0.4, body_gap=0.8,
                   title_size=10.3, body_size=8.4, linespacing=1.3, fc=tint(colour, 0.08),
                   ec=colour, lw=1.4)
        ax.add_patch(FancyBboxPatch((dx, y), 0.16, dh,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=colour, ec="none", zorder=4))
    arrow(ax, (q1[0] + q1[2], q1[1] + q1[3] / 2), (dx, 9.25 + 2.05 / 2),
          colour=STRATUM["card"], lw=1.5)
    text(ax, ((q1[0] + q1[2] + dx) / 2, q1[1] + q1[3] / 2 + 0.25), "yes", size=8.6,
         colour=STRATUM["card"], weight="bold")
    arrow(ax, (q2[0] + q2[2], q2[1] + q2[3] / 2), (dx, 5.85 + 2.05 / 2),
          colour=STRATUM["game"], lw=1.5)
    text(ax, ((q2[0] + q2[2] + dx) / 2, q2[1] + q2[3] / 2 + 0.25), "yes", size=8.6,
         colour=STRATUM["game"], weight="bold")
    arrow(ax, (q2[0] + q2[2] / 2, q2[1]), (dx, 3.05 + 1.35 / 2), colour=STRATUM["train"],
          lw=1.5, rad=0.3)
    text(ax, (q2[0] + q2[2] / 2 - 0.15, q2[1] - 0.5), "no", size=8.6, colour=MUTED,
         weight="bold", ha="right")


def _validation_outputs(ax, dx: float, dw: float) -> None:
    """What the two validation strata feed."""
    ox, ow, oh = 17.55, 4.25, 2.55
    top, bottom = 9.25 + 2.05, 5.85
    ax.plot([dx + dw + 0.1, dx + dw + 0.3, dx + dw + 0.3, dx + dw + 0.1],
            [top - 0.1, top - 0.1, bottom + 0.1, bottom + 0.1], color=SOFT, lw=1.1,
            zorder=3, solid_joinstyle="round")
    outs = [
        (top - oh, "validation sample", "a fixed sample of each stratum,\n2,048 "
         "records, the same every\nepoch: the two validation losses.\nThe card-"
         "disjoint one picks\nthe epoch a run keeps."),
        (bottom, "frozen probe set", "probe games drawn from both\nstrata and "
         "frozen once per\ncorpus under a digest: every\ncheckpoint is probed on "
         "the\nsame items."),
    ]
    for y, title, body in outs:
        arrow(ax, (dx + dw + 0.3, (top + bottom) / 2), (ox, y + oh / 2), colour=SOFT,
              rad=0.0)
        titled_box(ax, (ox, y, ow, oh), (title, body), pad=0.25, body_gap=0.72, title_size=9.8,
                   body_size=8.3, linespacing=1.3, ec=SOFT, lw=1.1)


def _strata_table(ax) -> None:
    """The vocabulary, as a table: what each stratum tests."""
    tx, ty = 0.3, 0.45
    box(ax, (tx, ty - 0.25, 10.0, 2.25), fc=PANEL, ec="none")
    cols = [("the game in training?", 5.4), ("its ability texts in training?", 8.35)]
    hy = ty + 1.55
    text(ax, (tx + 0.3, hy), "what each stratum tests", size=9.8, weight="bold", ha="left")
    for label, x in cols:
        text(ax, (x, hy), label, size=8.3, colour=MUTED)
    rows = [("game-disjoint", STRATUM["game"], "no", "yes"),
            ("card-disjoint", STRATUM["card"], "no", "not the held-out card's")]
    for i, (name, colour, a, b) in enumerate(rows):
        y = hy - 0.6 - i * 0.55
        ax.add_patch(Circle((tx + 0.42, y), 0.1, fc=colour, ec="none", zorder=4))
        text(ax, (tx + 0.65, y), name, size=9.0, ha="left", weight="bold")
        text(ax, (cols[0][1], y), a, size=9.0, colour=SOFT)
        text(ax, (cols[1][1], y), b, size=9.0, colour=SOFT)
    text(ax, (11.6, 2.35), "a whole game goes one way, never single records:\nrecords "
         "of one game share a board, so a held-out\ncard beside a training record "
         "would leak into it", size=8.2, colour=MUTED, ha="left", va="top",
         style="italic", linespacing=1.3)


def validation_strata() -> None:
    W, H = 22.0, 12.4
    fig, ax = canvas(W, H, scale=0.56, bottom=0.2)
    dx, dw = 11.6, 5.1
    _corpus_grid(ax)
    q1, q2 = _stratum_questions(ax)
    _stratum_destinations(ax, (dx, dw), (q1, q2))
    _validation_outputs(ax, dx, dw)
    _strata_table(ax)
    save(fig, "diagram-validation-strata")
