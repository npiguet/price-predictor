"""R5 — what the five color_lift labels actually taught the encoder."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

import numpy as np
import probe_lib as pl
import s_common as S
from _lib.jsonio import write_json
from _lib.probe_run import run_probe
from _lib.stats import auc, pearson_fisher_se, wcorr, wls
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class ColourCards:
    """Per card: which colours its cost has (N, 5), its pip total and its colour count."""

    own: np.ndarray
    pips: np.ndarray
    n_colors: np.ndarray


def colour_labels(fr: S.ProbeFrame) -> list[pl.Label]:
    return [fr.label(f"color_lift_{c}") for c in S.COLORS]


@dataclass(frozen=True)
class RidgeVsGbm:
    """One label's ridge probe and GBM, both fitted on the training cards and scored
    (validation R²) on the validation cards."""

    n_training: int
    n_validation: int
    alpha: float
    ridge: float
    gbm: float
    gbm_iterations: int


def ridge_and_gbm(fr: S.ProbeFrame, lab: pl.Label) -> RidgeVsGbm:
    """The ridge probe and the early-stopped GBM of one label's values."""
    emb = fr.emb
    tr, va = lab.have & fr.training, lab.have & fr.validation
    r2_ridge, alpha, _, _ = pl.ridge_fit_eval(
        pl.RidgeSplit(emb[tr], lab.y[tr], emb[va], lab.y[va], lab.w[tr]))
    g = S.gbm(400, 0.06, 0.15)
    g.fit(emb[tr], lab.y[tr], sample_weight=lab.w[tr])
    r2_gb = pl.r_squared(lab.y[va], g.predict(emb[va]), lab.w[va])
    return RidgeVsGbm(int(tr.sum()), int(va.sum()), alpha, r2_ridge, r2_gb, g.n_iter_)


def ridge_vs_gbm(fr: S.ProbeFrame) -> dict:
    """(a) the ridge ceiling of each colour label against a nonlinear upper
    bound, and the same GBM on play_score and played_rate for reference."""
    rows = []
    for c, lab in zip(S.COLORS, colour_labels(fr)):
        f = ridge_and_gbm(fr, lab)
        rows.append([c, f.n_training, f.n_validation, f.alpha,
                     f"{f.ridge:.4f}", f"{f.gbm:.4f}", f"{f.gbm - f.ridge:+.4f}",
                     f.gbm_iterations])
    ref = []
    for label_name in ("play_score", "played_rate"):
        f = ridge_and_gbm(fr, fr.label(label_name))
        ref.append([label_name, f"{f.ridge:.4f}", f"{f.gbm:.4f}"])
    return {"a_ridge_vs_gbm": rows, "a_reference_labels": ref}


def off_diagonal(fr: S.ProbeFrame, cards: ColourCards, lab, prd) -> dict:
    """(b) off-diagonal magnitude: is it quality, or pips?"""
    pips, n_colors = cards.pips, cards.n_colors
    off = ~cards.own
    n_off = off.sum(1)
    with np.errstate(invalid="ignore"):
        mean_off_pred = np.where(
            n_off > 0, np.nansum(np.where(off, prd, 0), 1) / np.maximum(n_off, 1), np.nan)
        lab_off = np.where(off, lab, np.nan)
        mean_off_lab = np.nanmean(lab_off, 1)
    sel = np.isfinite(mean_off_lab) & np.isfinite(mean_off_pred)
    rows = []
    for tag, y in (("predicted mean off-colour lift", mean_off_pred),
                   ("label mean off-colour lift", mean_off_lab)):
        for xname, x in (("pred play_score", np.asarray(fr.pred_h["play_score"], float)),
                         ("label play_score", fr.label("play_score").y),
                         ("pred played_rate", np.asarray(fr.pred_h["played_rate"], float)),
                         ("label played_rate", fr.label("played_rate").y),
                         ("total pips", pips),
                         ("n_colors", n_colors),
                         ("MV", fr.num("mv", 0))):
            m = sel & np.isfinite(x)
            r = wcorr(y[m], x[m])
            rows.append([tag, xname, int(m.sum()), f"{r:+.4f}",
                         f"±{pearson_fisher_se(r, int(m.sum())):.4f}"])
    return {"b_offdiag_correlates": rows,
            "b_frac_negative_pred": float(np.nanmean(np.where(off, prd, np.nan) < 0)),
            "b_frac_negative_lab": float(np.nanmean(lab_off < 0)),
            "b_mean_off_pred": float(np.nanmean(mean_off_pred)),
            "b_mean_off_lab": float(np.nanmean(mean_off_lab))}


def pair_relation(a: str, b: str) -> int:
    """1 for an allied colour pair, -1 for an enemy pair, 0 for a colour with itself."""
    pair = frozenset((a, b))
    return 1 if pair in S.ALLIED else -1 if pair in S.ENEMY else 0


# PAIR_RELATION[i, k]: how colour k stands to colour i.
PAIR_RELATION = np.array([[pair_relation(a, b) for b in S.COLORS] for a in S.COLORS])


def allied_enemy(mat: np.ndarray, own: np.ndarray, mono: np.ndarray):
    """Doubly-centre the off-diagonal cells of mono-colour cards, then split."""
    M = np.where(~own, mat, np.nan)[mono]
    M = M - np.nanmean(M, 1, keepdims=True)          # per-card centring
    M = M - np.nanmean(M, 0, keepdims=True)          # per-column centring
    relation = PAIR_RELATION[np.argmax(own[mono], 1)]
    finite = np.isfinite(M)
    # boolean indexing reads the cells row by row, the order the per-card loop read them
    a, e = M[finite & (relation == 1)], M[finite & (relation == -1)]
    diff = a.mean() - e.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + e.var(ddof=1) / len(e))
    return len(a), len(e), a.mean(), e.mean(), diff, se


def identity_share(fr: S.ProbeFrame, cards: ColourCards, labs) -> dict:
    """(d) how much of the colour labels is colour identity?"""
    own, pips, n_colors = cards.own, cards.pips, cards.n_colors
    emb, training, validation = fr.emb, fr.training, fr.validation
    # d1: can the embedding read colour identity off the text?
    rows_d1 = []
    for i, c in enumerate(S.COLORS):
        y = own[:, i].astype(int)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(emb[training], y[training])
        p = clf.predict_proba(emb[validation])[:, 1]
        acc = float(((p > 0.5).astype(int) == y[validation]).mean())
        rows_d1.append([c, int(y[validation].sum()), f"{acc:.4f}",
                        f"{auc(y[validation] == 1, p):.4f}"])

    # d2: R² of colour_lift from colour identity alone vs from the embedding
    rows_d2 = []
    ident = np.column_stack([own.astype(float), n_colors, pips, fr.num("mv", 0)])
    X_id = np.column_stack([np.ones(len(fr)), own.astype(float)])
    X_id2 = np.column_stack([np.ones(len(fr)), ident])
    for c, lab in zip(S.COLORS, labs):
        y, w = lab.y, lab.w
        tr, va = lab.have & training, lab.have & validation
        r2_id = pl.r_squared(y[va], X_id[va] @ wls(X_id[tr], y[tr], w[tr]).beta, w[va])
        b2 = wls(X_id2[tr], y[tr], w[tr]).beta
        r2_id2 = pl.r_squared(y[va], X_id2[va] @ b2, w[va])
        # embedding ridge, and embedding ridge on the identity-residual
        r2_emb, _, _, _ = pl.ridge_fit_eval(pl.RidgeSplit(emb[tr], y[tr], emb[va], y[va], w[tr]))
        resid = y - X_id2 @ b2
        r2_res, _, _, _ = pl.ridge_fit_eval(
            pl.RidgeSplit(emb[tr], resid[tr], emb[va], resid[va], w[tr]))
        rows_d2.append([c, f"{r2_id:.4f}", f"{r2_id2:.4f}", f"{r2_emb:.4f}", f"{r2_res:.4f}"])
    return {"d_identity_readoff": rows_d1, "d_identity_share": rows_d2}


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    own = S.card_colors(fr.join)                    # (N,5) bool: pip of that colour
    cards = ColourCards(own, fr.num("pips_total", 0), fr.num("n_colors", 0))
    labs = colour_labels(fr)
    lab = np.column_stack([lb.y for lb in labs])
    prd = np.column_stack([np.asarray(fr.pred_h[f"color_lift_{c}"], float) for c in S.COLORS])

    out = ridge_vs_gbm(fr)
    out |= off_diagonal(fr, cards, lab, prd)

    # (c) allied vs enemy on the doubly-centred off-diagonal residual
    mono = own.sum(1) == 1
    rows_c = []
    for tag, mat in (("predicted", prd), ("label", lab)):
        na, ne, ma, me, diff, se = allied_enemy(mat, own, mono)
        rows_c.append([tag, na, ne, f"{ma:+.5f}", f"{me:+.5f}", f"{diff:+.5f}",
                       f"{se:.5f}", f"{diff / se:+.1f}", f"{diff / pl.SD['color_lift']:+.3f}"])
    out["c_allied_enemy"] = rows_c
    out["c_n_mono"] = int(mono.sum())

    out |= identity_share(fr, cards, labs)

    write_json(args.out_dir / "s_r5.json", out, indent=1)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
