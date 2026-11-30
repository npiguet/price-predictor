"""C1 (R10) — the keyword ladder by layout-matched counterfactual edit.

Design A (the ranked table): creatures carrying exactly one keyword
``static:`` line have that line's *body* substituted for every other
keyword in the set. Every arm has identical layout, so the line-position
artifact R1c measured (0.11-0.49 SD for an inert line move) cancels
exactly; what is left is a within-line token substitution, whose null is
mean-zero at ~0.09 SD.

The full ordered pairwise matrix is reduced to a one-dimensional additive
scale by weighted least squares on ``delta(K->K') = v(K') - v(K)``, with a
cluster bootstrap over base cards and an antisymmetry consistency check.

Design B (absolute premium): delete the keyword line outright. That
carries the line-deletion artifact, so it is reported but does not drive
the ranking.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402

KEYWORDS = cc.KEYWORDS
MAX_PER_KW = 400
SEED = 0


def keyword_statics(stripped: str) -> list[tuple[int, str]]:
    out = []
    for i, ln in enumerate(cc.lines(stripped)):
        if ln.startswith("static: "):
            body = ln[len("static: "):].strip()
            if body in KEYWORDS:
                out.append((i, body))
    return out


def fit_scale(pairs: pd.DataFrame, labels: list[str], col: str) -> dict:
    """Weighted least squares for v with delta(K->K') = v(K') - v(K).

    Rows are weighted by sqrt(n carriers); a heavy sum-to-zero row pins the
    otherwise free additive constant.
    """
    idx = {k: i for i, k in enumerate(labels)}
    A = np.zeros((len(pairs), len(labels)))
    for r, (f, t) in enumerate(zip(pairs["from"], pairs["to"])):
        A[r, idx[t]] += 1.0
        A[r, idx[f]] -= 1.0
    w = np.sqrt(pairs["n"].to_numpy(float))
    A2 = np.vstack([A * w[:, None], np.full((1, len(labels)), 1e3)])
    y2 = np.concatenate([pairs[col].to_numpy(float) * w, [0.0]])
    v, *_ = np.linalg.lstsq(A2, y2, rcond=None)
    return {k: float(v[idx[k]]) for k in labels}


@dataclass(frozen=True)
class CarrierGroups:
    """The label set of a pairwise scale and, per label, the base-card rows
    that carry it (an empty group is a label nothing carries)."""

    groups: list[np.ndarray]
    labels: list[str]


def scale_from_matrix(W: np.ndarray, carriers: CarrierGroups) -> np.ndarray:
    """:func:`fit_scale` straight from the (n_base x n_label) prediction matrix,
    each label's carriers being the rows in its group."""
    labels = carriers.labels
    rows = []
    for gi, sel in enumerate(carriers.groups):
        if len(sel) == 0:
            continue
        means = W[sel].mean(axis=0)
        rows += [{"from": labels[gi], "to": labels[gj], "n": len(sel),
                  "delta": means[gj] - means[gi]}
                 for gj in range(len(labels)) if gj != gi]
    scale = fit_scale(pd.DataFrame(rows), labels, "delta")
    return np.array([scale[k] for k in labels])


def bootstrap_scales(Ws: list[np.ndarray], carriers: CarrierGroups,
                     n_boot: int, seed: int) -> list[np.ndarray]:
    """Per matrix in ``Ws``, (n_boot x n_label) scales refitted on carriers
    resampled within each group; every matrix sees the same resamples."""
    rng = np.random.default_rng(seed)
    boots = [np.empty((n_boot, len(carriers.labels))) for _ in Ws]
    for b in range(n_boot):
        res = [rng.choice(g, len(g), replace=True) if len(g) else g
               for g in carriers.groups]
        resampled = CarrierGroups(res, carriers.labels)
        for W, boot in zip(Ws, boots):
            boot[b] = scale_from_matrix(W, resampled)
    return boots


def _pair_rows(A: pl.Scored, gi: int, sel: np.ndarray) -> list[dict]:
    """The swaps from keyword ``gi`` to every other keyword over its carriers ``sel``."""
    rows = []
    for gj, kp in enumerate(KEYWORDS):
        if gj == gi:
            continue
        d = A.sp[sel, gj] - A.sp[sel, gi]
        rows.append({
            "from": KEYWORDS[gi], "to": kp, "n": int(len(sel)),
            **pl.mean_ci(d, "delta_sp", n_boot=1500),
            "delta_pr": float((A.pr[sel, gj] - A.pr[sel, gi]).mean()),
            "frac_pos": float((d > 0).mean()),
            "off_manifold": float((A.off[sel, gj] | A.off[sel, gi]).mean()),
        })
    return rows


def _pairwise_table(A: pl.Scored, groups: list[np.ndarray]) -> pd.DataFrame:
    """Per ordered keyword pair, the mean shift of swapping one for the other."""
    pair_rows = []
    for gi, sel in enumerate(groups):
        if len(sel):
            pair_rows += _pair_rows(A, gi, sel)
    return pd.DataFrame(pair_rows)


def _antisymmetry(pairs: pd.DataFrame) -> np.ndarray:
    """Per keyword pair, the sum of the two opposite swaps (zero if antisymmetric)."""
    piv = pairs.pivot(index="from", columns="to", values="delta_sp")
    asym = [piv.loc[a, b] + piv.loc[b, a]
            for i, a in enumerate(KEYWORDS) for b in KEYWORDS[i + 1:]
            if a in piv.index and b in piv.index]
    return np.array([v for v in asym if np.isfinite(v)])


def _fit_summary(pairs: pd.DataFrame, scale: dict) -> dict:
    """How well the additive scale reproduces the pairs, and how far the pair
    matrix is from antisymmetric."""
    fitted = np.array([scale[t] - scale[f] for f, t in zip(pairs["from"], pairs["to"])])
    resid = pairs["delta_sp"].to_numpy() - fitted
    wn = pairs["n"].to_numpy(float)
    fit_r2 = 1.0 - float((wn * resid ** 2).sum() /
                         (wn * (pairs["delta_sp"] - pairs["delta_sp"].mean()) ** 2).sum())
    asym = _antisymmetry(pairs)
    return {
        "scale_fit_r2": fit_r2,
        "scale_fit_resid_sd": float(np.sqrt((wn * resid ** 2).sum() / wn.sum())),
        "antisymmetry_mean": float(asym.mean()),
        "antisymmetry_max_abs": float(np.abs(asym).max()),
    }


def _scale_table(carriers: CarrierGroups, scales: tuple[dict, dict],
                 boots: tuple[np.ndarray, np.ndarray]) -> pd.DataFrame:
    scale, scale_pr = scales
    boot_sp, boot_pr = boots
    return pd.DataFrame({
        "keyword": KEYWORDS,
        "n_carriers": [len(g) for g in carriers.groups],
        "value_sp": [scale[k] for k in KEYWORDS],
        "ci_lo": np.quantile(boot_sp, 0.025, axis=0),
        "ci_hi": np.quantile(boot_sp, 0.975, axis=0),
        "value_pr": [scale_pr[k] for k in KEYWORDS],
        "pr_ci_lo": np.quantile(boot_pr, 0.025, axis=0),
        "pr_ci_hi": np.quantile(boot_pr, 0.975, axis=0),
    }).sort_values("value_sp", ascending=False)


def _deletion_table(D: pl.Scored, own: np.ndarray, A: pl.Scored,
                    groups: list[np.ndarray]) -> pd.DataFrame:
    """Design B: the premium of each keyword line over deleting it."""
    own_gi = np.array([KEYWORDS.index(k) for k in own])
    base_sp = A.sp[np.arange(len(own)), own_gi]
    base_pr = A.pr[np.arange(len(own)), own_gi]
    del_rows = []
    for gi, k in enumerate(KEYWORDS):
        sel = groups[gi]
        if len(sel) == 0:
            continue
        del_rows.append(pl.contrast_row(
            pl.ArmDelta(base_sp[sel] - D.sp[sel], base_pr[sel] - D.pr[sel], D.off[sel]),
            pl.ContrastStyle(key="premium_sp", pr_key="premium_pr", n_boot=1500),
            {"keyword": k}))
    return pd.DataFrame(del_rows).sort_values("premium_sp", ascending=False)


def _score_keyword_swaps(paths: pl.EncoderPaths,
                         C: cc.CardCorpus, hits: list, base_rows: np.ndarray) -> pl.Scored:
    print(f"[A] encoding {len(base_rows) * len(KEYWORDS)} texts", flush=True)
    return pl.score_arms(paths, base_rows, KEYWORDS, lambda r, k: cc.replace_in_line(
        C.text[r], hits[r][0][0], f"static: {k}"))


def _solo_keyword_bases(C: cc.CardCorpus, hits: list,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The sampled creatures carrying exactly one keyword line, and that keyword."""
    solo_kw = np.array([h[0][1] if len(h) == 1 else "" for h in hits])
    base_rows = np.concatenate([
        cc.sample_rows(C.is_creature & (solo_kw == k), MAX_PER_KW, rng) for k in KEYWORDS])
    return base_rows, solo_kw[base_rows]


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    rng = np.random.default_rng(SEED)
    C = cc.CardCorpus.of(pl.load_frame(paths, text=True))

    hits = [keyword_statics(s) for s in C.text]
    base_rows, own = _solo_keyword_bases(C, hits, rng)
    print(f"[A] base cards: {len(base_rows)}", flush=True)

    A = _score_keyword_swaps(paths, C, hits, base_rows)
    carriers = CarrierGroups([np.flatnonzero(own == k) for k in KEYWORDS], KEYWORDS)

    np.savez_compressed(paths.out_dir / "c1_pairwise_raw.npz",
                        rows=base_rows, own=own, keywords=np.array(KEYWORDS),
                        sp=A.sp, pr=A.pr, dist=A.dist)

    pairs = _pairwise_table(A, carriers.groups)
    pairs.to_csv(paths.out_dir / "c1_pairwise.csv", index=False)

    scale = fit_scale(pairs, KEYWORDS, "delta_sp")
    scale_pr = fit_scale(pairs, KEYWORDS, "delta_pr")
    boot_sp, boot_pr = bootstrap_scales([A.sp, A.pr], carriers, 600, seed=11)
    fit = _fit_summary(pairs, scale)
    pl.write_table(_scale_table(carriers, (scale, scale_pr), (boot_sp, boot_pr)),
                   paths.out_dir / "c1_scale.csv")

    D = pl.score_texts(paths, [cc.drop_line(C.text[r], hits[r][0][0]) for r in base_rows])
    dele = _deletion_table(D, own, A, carriers.groups)
    pl.write_table(dele, paths.out_dir / "c1_delete.csv")

    rank_a = pd.Series([scale[k] for k in dele["keyword"]]).rank()
    summary = {
        "n_base_A": int(len(base_rows)), "n_arms_A": int(len(base_rows) * len(KEYWORDS)),
        **fit,
        "off_manifold_A": float(A.off.mean()),
        "off_manifold_delete": float(D.off.mean()),
        "spearman_A_vs_B": float(rank_a.corr(
            dele["premium_sp"].reset_index(drop=True).rank(), method="spearman")),
        "mean_delete_premium": float(dele["premium_sp"].mean()),
        "scale_sp": {k: float(scale[k]) for k in KEYWORDS},
        "scale_pr": {k: float(scale_pr[k]) for k in KEYWORDS},
    }
    pl.write_summary(summary, paths.out_dir / "c1_summary.json")


if __name__ == "__main__":
    sys.exit(main())
