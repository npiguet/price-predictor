"""C11 — the pip-intensity ladder: mana value held fixed, generic swapped for pips.

Extends C2's pairwise pip substitutions into a full ladder. Base cards are
real cards whose printed cost is a single colored pip plus generic {k}{M},
k 2–6 ({M} = one fixed color W–G; not the colorless symbol {C}). Each is
re-encoded at the four color intensities its own mana value allows —
{k+1}, {k}{M}, {k-1}{M}{M}, {k-2}{M}{M}{M} — and both labels are read as
same-card deltas against the printed single-pip form.

Rows are written per card class (vanilla creature / creature with text /
noncreature spell / other permanent, the generic sweep's classes) pooled
over colors, plus pooled-class rows per color (``class`` = ``all``) and one
grand row (``class`` = ``all``, ``color`` = ``all``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from probe_lib import label_ci  # noqa: E402

SEED = 13
CAP = 300
CLASSES = tuple(cc.CardClass)
N_ARMS = 4  # {k+1}, {k}{M}, {k-1}{M}{M}, {k-2}{M}{M}{M}
PRINTED_ARM = 1  # the printed single-pip form every delta is read against


def arms(g: int, color: str) -> list[str]:
    m = f"{{{color}}}"
    return [cc.fmt_cost(g + 1, ""), cc.fmt_cost(g, m), cc.fmt_cost(g - 1, m * 2),
            cc.fmt_cost(g - 2, m * 3)]


def single_pip_bases(C: cc.CardCorpus) -> np.ndarray:
    """Cards whose printed cost is one coloured pip plus a generic 2-6."""
    return np.array([p is not None and p.pips.count("{") == 1 and 2 <= p.generic <= 6
                     for p in C.parsed_cost], dtype=bool)


def pick_bases(C: cc.CardCorpus, rng: np.random.Generator) -> np.ndarray:
    """Up to ``CAP`` single-pip base cards per class, class by class."""
    single_pip = single_pip_bases(C)
    picked: list[np.ndarray] = []
    for cname in CLASSES:
        idx = cc.sample_rows(single_pip & (C.card_class == cname), CAP, rng)
        print(f"[{cname}] {len(idx)} base cards", flush=True)
        picked.append(idx)
    return np.concatenate(picked)


def ladder_groups(cls: np.ndarray, color: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    """``(class, color, mask)``: each class over colors, each color over classes,
    then every base card."""
    groups = [(str(c), "all", cls == c) for c in CLASSES]
    groups += [("all", m, color == m) for m in "WUBRG"]
    groups.append(("all", "all", np.ones(len(cls), bool)))
    return groups


def ladder_row(L: pl.Scored, group: tuple[str, str, np.ndarray], pips: int) -> dict:
    """One group's same-card deltas at ``pips`` against the printed form."""
    cname, cl, m = group
    ds = L.sp[m, pips] - L.sp[m, PRINTED_ARM]
    dp = L.pr[m, pips] - L.pr[m, PRINTED_ARM]
    return {
        "class": cname, "color": cl, "n_pips": pips, "n": int(m.sum()),
        "d_play_score_sd": float(ds.mean()), **label_ci(ds, "ds_ci_lo", "ds_ci_hi"),
        "d_played_rate_sd": float(dp.mean()), **label_ci(dp, "dp_ci_lo", "dp_ci_hi"),
        "off_manifold": float(L.off[m][:, pips].mean()),
    }


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    C = cc.CardCorpus.of(pl.load_frame(paths, text=True))
    parsed = C.parsed_cost
    idx_all = pick_bases(C, np.random.default_rng(SEED))
    color = np.array([parsed[r].first_colour for r in idx_all])

    # the four intensity arms differ per card, so the arm index picks from its own list
    L = pl.score_arms(paths, idx_all, range(N_ARMS), lambda r, k: cc.set_cost(
        C.text[r], arms(parsed[r].generic, parsed[r].first_colour)[k]))

    rows = [ladder_row(L, group, pips)
            for group in ladder_groups(C.card_class[idx_all], color) for pips in range(N_ARMS)]
    pl.write_table(rows, paths.out_dir / "c11_pip_ladder.csv")


if __name__ == "__main__":
    sys.exit(main())
