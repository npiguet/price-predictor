"""C12 — the encoder's mana curve: the best-read cost for each vanilla statline.

For every statline P/T (P 0–8, T 1–8) written onto real vanilla creature
bodies, the cost is swept from {M} to {9}{M} (one pip of the card's own color
kept, so mana value runs 1–10), and the winnability label is read at each
step. The mana value that maximizes predicted winnability for a statline is
the encoder's idea of that statline being on curve.

The best-value table is the unrestricted argmax over the full sweep; each
(statline, mana value) cell also records how many real vanilla creatures
occupy it (``n_real``), for readers who want to know which cells the game
has actually printed.

Vanilla is ``Card.is_vanilla``, the battery's one vanilla: no line besides
the name, mana cost, types and a numeric power toughness. The run also
prints how many cards a looser ``no ability lines`` test would add: cards
whose converted text carries uncounted ``text:`` / ``alternate cost:`` /
``additional cost:`` lines (Scornful Egotist, Bayou Groff).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402

SEED = 17
N_BASES = 100
POWERS = list(range(0, 9))
TOUGHS = list(range(1, 9))
GENERIC = list(range(0, 10))


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def report_vanilla(C: cc.CardCorpus) -> None:
    """Print the vanilla count and the looser no-ability cards it leaves out."""
    loose = C.is_creature & C.literal_pt & (C.n_abilities == 0)
    print(f"{int(C.is_vanilla.sum())} strict-vanilla creatures "
          f"({int((loose & ~C.is_vanilla).sum())} looser no-ability cards "
          "excluded for text:/alternate cost:/additional cost: lines)",
          flush=True)


def real_cells(C: cc.CardCorpus, mv: np.ndarray) -> Counter:
    """How many real vanilla creatures occupy each (P, T, MV) cell."""
    rows = np.flatnonzero(C.is_vanilla & C.has_plain_cost & C.has_statline)
    return Counter((int(C.power[r]), int(C.toughness[r]), int(mv[r])) for r in rows)


def sweep_texts(text: str, colour: str) -> list[str]:
    """``text`` at every statline and generic cost, one ``colour`` pip kept,
    in (power, toughness, generic) order."""
    texts = []
    for p, t in itertools.product(POWERS, TOUGHS):
        body = cc.set_pt(text, p, t)
        texts += [cc.set_cost(body, cc.fmt_cost(g, f"{{{colour}}}")) for g in GENERIC]
    return texts


def curve_rows(scored: pl.Scored, n_real: Counter) -> list[dict]:
    """Per (P, T, MV) cell: the mean read over the bases and the real count."""
    return [{
        "power": p, "toughness": t, "mv": g + 1,
        "play_score_sd": float(scored.sp[:, pi, ti, gi].mean()),
        "off_manifold": float(scored.off[:, pi, ti, gi].mean()),
        "n_real": n_real.get((p, t, g + 1), 0),
    } for (pi, p), (ti, t), (gi, g)
        in itertools.product(enumerate(POWERS), enumerate(TOUGHS), enumerate(GENERIC))]


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = pl.load_frame(paths, text=True)
    C = cc.CardCorpus.of(j)
    report_vanilla(C)
    n_real = real_cells(C, pl.num(j, "mv"))

    elig = cc.sample_rows(C.is_vanilla & C.has_pip, N_BASES, np.random.default_rng(SEED))
    print(f"{len(elig)} vanilla bases: {list(j.loc[elig, 'name'][:8])}",
          flush=True)

    texts = [t for r in elig for t in sweep_texts(C.text[r], C.parsed_cost[r].first_colour)]
    scored = pl.score_texts(paths, texts).reshape(len(elig), len(POWERS), len(TOUGHS), len(GENERIC))

    df = pd.DataFrame(curve_rows(scored, n_real))
    df.to_csv(paths.out_dir / "c12_on_curve.csv", index=False)

    best = (df.loc[df.groupby(["power", "toughness"])["play_score_sd"].idxmax()]
            .pivot(index="power", columns="toughness", values="mv"))
    print("best MV by statline (rows P, cols T):", flush=True)
    print(best.to_string(), flush=True)
    best.to_csv(paths.out_dir / "c12_best_mv.csv")


if __name__ == "__main__":
    sys.exit(main())
