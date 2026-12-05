"""R4 — cast_lift label anatomy: is it a (play_score, MV) re-encoding?"""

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
from _lib.stats import (
    CrossFit,
    oof_predict,
    pearson_fisher_se,
    wcorr,
    weighted_rms,
    wls,
)
from sklearn.linear_model import LinearRegression

OTHER_LABELS = ("play_score", "draw_score", "played_rate", "played_rate@logit")


@dataclass(frozen=True)
class CastRows:
    """The cast_lift label, the validation cards carrying it (``sel``), and each card's
    mana value and total pips."""

    cast: pl.Label
    sel: np.ndarray
    mv: np.ndarray
    pips: np.ndarray


def output_correlations(fr: S.ProbeFrame, cast_rows: CastRows) -> list[list]:
    """(a) the honest cast_lift prediction and label against the other labels,
    MV and pips, on validation cards."""
    cast, sel, mv, pips = cast_rows.cast, cast_rows.sel, cast_rows.mv, cast_rows.pips
    pred_h, n = fr.pred_h, int(sel.sum())
    lab_play, lab_rate = fr.label("play_score").y, fr.label("played_rate").y
    pairs = {
        "pred cast_lift ↔ pred play_score": (pred_h["cast_lift"], pred_h["play_score"]),
        "pred cast_lift ↔ pred draw_score": (pred_h["cast_lift"], pred_h["draw_score"]),
        "pred cast_lift ↔ pred played_rate": (pred_h["cast_lift"], pred_h["played_rate"]),
        "pred cast_lift ↔ MV": (pred_h["cast_lift"], mv),
        "pred cast_lift ↔ total pips": (pred_h["cast_lift"], pips),
        "pred cast_lift ↔ label cast_lift": (pred_h["cast_lift"], cast.y),
        "label cast_lift ↔ label play_score": (cast.y, lab_play),
        "label cast_lift ↔ label played_rate": (cast.y, lab_rate),
        "label cast_lift ↔ MV": (cast.y, mv),
        "label cast_lift ↔ total pips": (cast.y, pips),
        "pred play_score ↔ label play_score": (pred_h["play_score"], lab_play),
    }
    rows = []
    for name, (a, b) in pairs.items():
        a = np.asarray(a, float)[sel]
        b = np.asarray(b, float)[sel]
        r_u, r_w = wcorr(a, b), wcorr(a, b, cast.w[sel])
        rows.append([name, n, f"{r_u:+.4f}", f"±{pearson_fisher_se(r_u, n):.4f}",
                     f"{r_w:+.4f}"])
    return rows


def r2_of(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """In-sample and 5-fold-CV weighted R² of the WLS fit."""
    ins = pl.r_squared(y, X @ wls(X, y, w).beta, w)
    pred = oof_predict(LinearRegression(fit_intercept=False), X, y,
                       CrossFit(S.permutation_folds(len(y)), weight=w))
    return ins, pl.r_squared(y, pred, w)


def incremental_validity(fr: S.ProbeFrame, cast_rows: CastRows) -> dict:
    """(c) what the cast_lift label adds over play_score, MV and played_rate,
    in both directions, and how much of its weight vector the other labels span."""
    cast, sel, pips = cast_rows.cast, cast_rows.sel, cast_rows.pips
    p = fr.pred_h
    mvc = pl.mv_controls(fr.join)

    def design(cols):
        return np.column_stack([np.ones(int(sel.sum()))]
                               + [np.asarray(c, float)[sel] for c in cols])

    y, w = cast.y[sel], cast.w[sel]
    core = [p["play_score"], *mvc, p["played_rate"]]
    blocks = {
        "MV, MV²": [*mvc],
        "pred play_score": [p["play_score"]],
        "pred play_score + MV, MV²": [p["play_score"], *mvc],
        "pred play_score + MV, MV² + pred played_rate": core,
        "… + pred cast_lift": core + [p["cast_lift"]],
        "… + pred draw_score too":
            [p["play_score"], p["draw_score"], *mvc, p["played_rate"], p["cast_lift"]],
        "pred cast_lift alone": [p["cast_lift"]],
        "pred cast_lift + MV, MV²": [p["cast_lift"], *mvc],
    }
    out: dict = {}
    rows, prev = [], None
    for name, cols in blocks.items():
        ins, cv = r2_of(design(cols), y, w)
        rows.append([name, len(cols), f"{ins:.4f}", f"{cv:.4f}",
                     "" if prev is None else f"{cv - prev:+.4f}"])
        if name.startswith("pred play_score + MV, MV² + pred played_rate"):
            prev = cv
        if name == "… + pred cast_lift":
            out["c_delta_cv_r2_from_cast_head"] = cv - prev
            out["c_full_cv_r2"] = cv
            prev = cv
    out["c_nested"] = rows

    # residual SD in label-SD units for the two key models
    for name, cols in (("without cast label", core), ("with cast label", core + [p["cast_lift"]])):
        X = design(cols)
        beta = wls(X, y, w).beta
        out[f"c_resid_sd_{name}"] = weighted_rms(y - X @ beta, w)

    # the mirror question: is the *predicted* cast_lift a re-encoding?
    yp = np.asarray(p["cast_lift"], float)[sel]
    rows_m = []
    for name, cols in (("pred play_score", [p["play_score"]]),
                       ("+ MV, MV²", [p["play_score"], *mvc]),
                       ("+ pred played_rate", core),
                       ("+ pred draw_score",
                        [p["play_score"], p["draw_score"], *mvc, p["played_rate"]]),
                       ("+ total pips",
                        [p["play_score"], p["draw_score"], *mvc, p["played_rate"], pips])):
        X = design(cols)
        rows_m.append([name, f"{pl.r_squared(yp, X @ wls(X, yp, w).beta, w):.4f}"])
    out["c_pred_cast_reencoding"] = rows_m

    # what fraction of the cast label's 512 weights is spanned by the other labels?
    B = np.stack([fr.ph.probes[h].coef for h in OTHER_LABELS], 1)
    c = fr.ph.probes["cast_lift"].coef
    proj = B @ np.linalg.lstsq(B, c, rcond=None)[0]
    out["c_weightvec_span_fraction"] = float((proj @ proj) / (c @ c))
    return out


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    mv = fr.num("mv", 0)
    pips = fr.num("pips_total", 0)
    cast = fr.label("cast_lift")
    sel = fr.validation & cast.have
    cast_rows = CastRows(cast, sel, mv, pips)

    out: dict = {"a_n_validation": int(sel.sum()),
                 "a_corr": output_correlations(fr, cast_rows)}
    # (b) probe-weight cosines
    out["b_cosines"] = {
        f"{tag} cast_lift·{other}": S.cosine(ps.probes["cast_lift"].coef, ps.probes[other].coef)
        for tag, ps in (("honest", fr.ph), ("fidelity", fr.pf))
        for other in OTHER_LABELS
    }
    out |= incremental_validity(fr, cast_rows)

    write_json(args.out_dir / "s_r4.json", out, indent=1)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
