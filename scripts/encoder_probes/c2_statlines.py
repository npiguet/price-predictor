"""C2 (R11) — statlines and costs, by pure within-line token substitution.

Nothing here adds or removes a line: every arm edits the digits inside an
existing ``power toughness:`` or ``mana cost:`` line, which R1c showed is
the clean, mean-zero null family (~0.09 SD).

(i)   power-vs-toughness asymmetry at fixed P+T;
(ii)  the N/N integer sweep (also an R7-style monotonicity check);
(iii) the generic-cost sweep and the ``{X}`` question;
(iv)  pip substitutions: {1}{W} -> {W}{W} (harder) and -> {2} (colorless).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci  # noqa: E402

PIP_SWAPS = (
    ("{1}{W}", ["{W}{W}", "{2}"]),
    ("{1}{U}", ["{U}{U}", "{2}"]),
    ("{1}{B}", ["{B}{B}", "{2}"]),
    ("{1}{R}", ["{R}{R}", "{2}"]),
    ("{1}{G}", ["{G}{G}", "{2}"]),
    ("{2}{W}", ["{1}{W}{W}", "{3}"]),
    ("{2}{R}", ["{1}{R}{R}", "{3}"]),
)


def sweep_table(col: str, values: list, S: pl.Scored) -> pd.DataFrame:
    """Mean read-off at each sweep value over the fixed bodies, with its CI."""
    cis = [bootstrap_ci(S.sp[:, i], Resample(seed=7)) for i in range(len(values))]
    tab = pd.DataFrame({
        col: values,
        "score_play_sd": S.sp.mean(axis=0),
        "ci_lo": [lo for lo, _ in cis],
        "ci_hi": [hi for _, hi in cis],
        "played_rate_sd": S.pr.mean(axis=0),
        "off_manifold": S.off.mean(axis=0),
    })
    tab["marginal"] = tab["score_play_sd"].diff()
    return tab


def _costed(text: str, new_cost: str | None) -> str:
    return text if new_cost is None else cc.set_cost(text, new_cost)


def _pt_contrasts(M: np.ndarray) -> dict[str, np.ndarray]:
    # arm 1 is +2 in P-T, arm 2 is -2; the gradient is per point of P-T
    return {"P+1/T-1 vs base (+2 in P-T)": M[:, 1] - M[:, 0],
            "P-1/T+1 vs base (-2 in P-T)": M[:, 2] - M[:, 0],
            "gradient per point of P-T": (M[:, 1] - M[:, 2]) / 4.0}


def _pt_by_size(paths: pl.EncoderPaths, A: pl.Scored, bt: np.ndarray) -> None:
    """The gradient by total-size bucket."""
    grad = (A.sp[:, 1] - A.sp[:, 2]) / 4.0
    br = []
    for lo_, hi_ in ((4, 5), (6, 6), (7, 8)):
        m = (bt >= lo_) & (bt <= hi_)
        if m.sum() < 20:
            continue
        br.append({"P+T": f"{lo_}-{hi_}" if lo_ != hi_ else str(lo_),
                   "n": int(m.sum()), **pl.mean_ci(grad[m], "gradient_per_point")})
    pl.write_table(br, paths.out_dir / "c2_pt_by_size.csv")


def _pt_asymmetry(paths: pl.EncoderPaths, C: cc.CardCorpus, rng: np.random.Generator) -> dict:
    """(i) P vs T at fixed total."""
    power, tough = C.power, C.toughness
    tot = power + tough
    elig = cc.sample_rows(C.is_creature & C.literal_pt & np.isfinite(tot) & (tot >= 4)
                          & (tot <= 8) & (power >= 1) & (tough >= 2), 900, rng)
    A = pl.score_arms(paths, elig, [(0, 0), (1, -1), (-1, 1)], lambda r, d: C.text[r] if d == (0, 0)
                      else cc.set_pt(C.text[r], int(power[r]) + d[0], int(tough[r]) + d[1]))
    pl.write_table([pl.contrast_row(pl.ArmDelta(v), lead={"contrast": name})
                    for name, v in _pt_contrasts(A.sp).items()],
                   paths.out_dir / "c2_pt_asymmetry.csv")
    pr = list(_pt_contrasts(A.pr).values())
    out = {"pt_asymmetry_pr": {"up": float(pr[0].mean()), "down": float(pr[1].mean()),
                               "gradient_per_point": float(pr[2].mean())},
           "pt_asymmetry_off_manifold": float(A.off.mean())}
    _pt_by_size(paths, A, tot[elig])
    return out


def _plain_cost(cost: str) -> bool:
    """No cost, or a plain one (``cc.parse_cost``) whose generic is one digit."""
    parsed = cc.parse_cost(cost)
    return cost == "" or (parsed is not None and parsed[0] <= 9)


def _sweeps(paths: pl.EncoderPaths,
            j: pd.DataFrame, C: cc.CardCorpus, rng: np.random.Generator) -> dict:
    """(ii) the N/N integer sweep and (iii) the generic-cost sweep, on the same
    fixed vanilla bodies."""
    cost = np.array(C.cost)
    bodies = cc.sample_rows(C.is_creature & C.literal_pt & (C.n_abilities == 0)
                            & np.array([_plain_cost(c) for c in cost]), 40, rng)
    print(f"[sweeps] {len(bodies)} vanilla bodies: "
          f"{list(j.loc[bodies, 'name'][:8])}", flush=True)

    Ns = list(range(0, 13))
    S = pl.score_arms(paths, bodies, Ns, lambda r, n: cc.set_pt(C.text[r], n, n))
    pl.write_table(sweep_table("N", Ns, S), paths.out_dir / "c2_nn_sweep.csv")
    breaks = [int(n) for n, d in zip(Ns[1:], np.diff(S.sp.mean(axis=0))) if d < 0]

    Cs = [f"{{{k}}}" for k in range(0, 10)]
    pl.write_table(sweep_table("cost", Cs, pl.score_arms(
        paths, bodies, Cs, lambda r, c: _costed(C.text[r], c))), paths.out_dir / "c2_mv_sweep.csv")
    return {"nn_monotone_breaks": breaks}


def _x_question(paths: pl.EncoderPaths, C: cc.CardCorpus, rng: np.random.Generator) -> None:
    """(iii.b) the {X} question: X rewritten to a fixed generic, or deleted."""
    cost = np.array(C.cost)
    has_x = np.array(["{X}" in c for c in cost])
    xr = cc.sample_rows(has_x & ~C.is_creature, 250, rng)
    X = pl.score_arms(paths, xr, [None, "{3}", "", "{1}", "{6}"], lambda r, rep: _costed(
        C.text[r], None if rep is None else cost[r].replace("{X}", rep, 1) or "{0}"))
    xrows = pl.contrasts(X, pl.ContrastPlan(
        ["{X} -> {1}", "{X} -> {3}", "{X} -> {6}", "{X} deleted"], cols=[3, 1, 4, 2]))

    # reverse: a generic pip -> {X} on non-X spells
    plain = cc.sample_rows(~has_x & ~C.is_creature
                           & np.array([bool(re.match(r"^\{[1-9]\}", c)) for c in cost]),
                           250, rng)
    X2 = pl.score_arms(paths, plain, [False, True], lambda r, to_x: _costed(
        C.text[r], re.sub(r"^\{[1-9]\}", "{X}", cost[r]) if to_x else None))
    xrows += pl.contrasts(X2, pl.ContrastPlan(["generic pip -> {X} (non-X spells)"]))
    pl.write_table(xrows, paths.out_dir / "c2_x_cost.csv")


def _pip_swaps(paths: pl.EncoderPaths, C: cc.CardCorpus, rng: np.random.Generator) -> None:
    """(iv) pip substitutions."""
    cost = np.array(C.cost)
    pip_rows = []
    for base_cost, arms in PIP_SWAPS:
        mask = cost == base_cost
        if mask.sum() < 30:
            continue
        P = pl.score_arms(paths, cc.sample_rows(mask, 400, rng), [None, *arms],
                          lambda r, c: _costed(C.text[r], c))
        pip_rows += pl.contrasts(P, pl.ContrastPlan(arms, field="arm", lead={"base": base_cost}))
    pl.write_table(pip_rows, paths.out_dir / "c2_pips.csv")


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    j = pl.load_frame(paths, text=True)
    C = cc.CardCorpus.of(j)
    rng = np.random.default_rng(5)
    out = _pt_asymmetry(paths, C, rng)
    out |= _sweeps(paths, j, C, rng)
    _x_question(paths, C, rng)
    _pip_swaps(paths, C, rng)
    pl.write_summary(out, paths.out_dir / "c2_summary.json")


if __name__ == "__main__":
    sys.exit(main())
