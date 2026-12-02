"""What a checkpoint or run name says: its run, stage, colour and marker, and which names a
chart shows."""

from __future__ import annotations

from functools import cache

import lineage
from chart_style import WIDTH_COLOUR, shade
from lineage import CHECKPOINTS, RUN_LIST, RUNS, WIDTH_OF

from make_charts_parts.data import csv
from make_charts_parts.style import (
    EARLIER_GRAY,
    GEN1_GRAY,
    NO_COPIES_GRAY,
    PHASE_SHADE,
    STAGE_LINE,
    STAGE_MARKER,
)

#: Run B256's own lowest card-disjoint epoch, probed but not kept: the run never went
#: below the checkpoint it started from, so it keeps run A256's epoch 53 (the gen-2
#: record's run lineage). Drawn half filled.
UNKEPT_BEST = "B256 best"
#: The arms trained without lethality copies, earliest first.
NO_COPY_RUNS = [r.name for r in RUN_LIST if not r.copies]


def run_of(checkpoint: str) -> str:
    return checkpoint if checkpoint in WIDTH_OF else checkpoint.split(" ")[0]


def stage_of(name: str) -> str:
    """``arm``, ``A`` or ``B`` for a run or checkpoint; ``none`` without copies; ``gen-1``."""
    run = run_of(name)
    return "gen-1" if run == "gen-1" else lineage.stage(RUNS[run])


def run_colour(run: str) -> tuple | str:
    """The line colour of a run: its width's hue at its stage's lightness, grey without copies."""
    stage = stage_of(run)
    if stage == "gen-1":
        return GEN1_GRAY
    if stage == "none":
        return EARLIER_GRAY if run_of(run) == "e64 (earlier inputs)" else NO_COPIES_GRAY
    return shade(WIDTH_COLOUR[WIDTH_OF[run_of(run)]], PHASE_SHADE[stage])


def checkpoint_marker(checkpoint: str, ms: float = 6.5) -> dict:
    """``plot`` keywords for one checkpoint: width colour, stage shape, kept filled, last hollow.

    ``B256 best`` is run B256's own lowest epoch, which it did not keep (it keeps run
    A256's epoch 53), and is half filled.
    """
    stage = stage_of(checkpoint)
    colour = run_colour(checkpoint)
    if stage in ("none", "gen-1"):
        edge = "#666666" if stage == "none" else GEN1_GRAY
        marker = "^" if stage == "none" else "X"
    else:
        edge = WIDTH_COLOUR[WIDTH_OF[run_of(checkpoint)]]
        marker = STAGE_MARKER[stage]
    style = dict(marker=marker, color=colour, mec=edge, mew=1.2, ms=ms * (0.92 if marker == "s"
                                                                          else 1.0), ls="none")
    if is_hollow(checkpoint):
        style["mfc"] = "white"
    elif checkpoint == UNKEPT_BEST:
        style.update(fillstyle="left", mfcalt="white")
    return style


def run_line(run: str) -> dict:
    """``plot`` keywords for a run's line: colour by width and stage, style by stage."""
    stage = stage_of(run)
    return dict(color=run_colour(run), ls=STAGE_LINE.get(stage, "-"),
                lw=1.0 if stage in ("none", "gen-1") else 1.5)


def present(names, available) -> list[str]:
    return [n for n in names if n in set(available)]


@cache
def merged_pairs() -> dict[str, str]:
    """``{"X best": "X last"}`` for each run whose last epoch is its kept one."""
    ck = csv("checkpoints.csv").set_index("checkpoint")
    pairs = {name.replace(" last", " best"): name for name in ck.index if is_last(name)}
    return {best: last for best, last in pairs.items() if best in ck.index
            and ck.loc[best, "epoch"] == ck.loc[last, "epoch"]}


def is_last(checkpoint: str) -> bool:
    """Whether ``checkpoint`` names a continuation run's last epoch."""
    return checkpoint.endswith(" last")


def is_merged(checkpoint: str) -> bool:
    """Whether ``checkpoint`` is one half of a run whose last epoch is its kept one."""
    return checkpoint in merged_pairs() or checkpoint in merged_pairs().values()


def is_merged_last(checkpoint: str) -> bool:
    """Whether ``checkpoint`` is a run's last epoch that is also its kept one: drawn once,
    as the kept epoch."""
    return is_last(checkpoint) and is_merged(checkpoint)


def is_hollow(checkpoint: str) -> bool:
    """Whether ``checkpoint`` is a run's last epoch apart from its kept one: a hollow marker."""
    return is_last(checkpoint) and not is_merged(checkpoint)


def short(name: str) -> str:
    """The name the records use for a checkpoint; a merged run's kept epoch reads "= last"."""
    if name.endswith(" best") and is_merged(name):
        return f"{name} = last"
    return name


def gen2(available, copies_only: bool = False) -> list[str]:
    """The gen-2 checkpoints in ``available``, in lineage order, each merged run once."""
    names = [n for n in present(CHECKPOINTS, available) if not is_merged_last(n)]
    return [n for n in names if stage_of(n) != "none"] if copies_only else names


def gen2_checkpoints(available) -> list[tuple[int, str, str]]:
    """``(width, checkpoint, label)`` by width of e, in lineage order, each merged run once."""
    pairs = merged_labels(present(CHECKPOINTS, available))
    return sorted(((WIDTH_OF[run_of(n)], n, label) for n, label in pairs),
                  key=lambda t: t[0])


def merged_labels(names: list[str]) -> list[tuple[str, str]]:
    """``(checkpoint, label)`` for ``names``, a run's last epoch dropped when it is its best."""
    return [(n, short(n)) for n in names if not is_merged_last(n)]
