"""R18 — the nameability curve: how much of the encoder's taste is a feature list.

The curve (``s_r18.json``, ``s_r18_curve.pkl``) is 5-fold CV over every card.
The honest probe's 0.370 is the encoder's own seed-42 validation split, so the top of
the curve is refitted on the encoder's training split and scored on its validation split,
beside the union model, so the two numbers answer the same question
(``s_r18b.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import probe_lib as pl
import s_common as S
from _lib.jsonio import write_json
from _lib.probe_run import run_probe
from _lib.stats import CrossFit, oof_predict, weighted_var, wls
from sklearn.linear_model import LinearRegression

LABELS = ("play_score", "played_rate")
# The upper bound on the text-explainable share of shrunk_play_score's variance,
# from the identical-text equivalence classes: p0_report.md's "explainable
# (vs members)" on the record's run (r2a_memorization's docstring quotes the
# same <=0.515; that report is not kept). s_r18 reprints it beside its curve.
EXPLAINABLE_VS_MEMBERS = 0.515


@dataclass(frozen=True)
class CvData:
    """The rows one CV fit reads: features, label, weight and the categorical columns."""

    X: np.ndarray
    y: np.ndarray
    w: np.ndarray
    cat_idx: list[int]


def cv_r2(data: CvData, model: str) -> float:
    """5-fold CV weighted R² of the gradient-boosted or the linear fit."""
    X, y, w = data.X, data.y, data.w
    if model == "gbm":
        est, Xd = S.gbm(250, 0.08, 0.12, data.cat_idx), X
    else:
        est, Xd = LinearRegression(fit_intercept=False), np.column_stack([np.ones(len(y)), X])
    oof = oof_predict(est, Xd, y, CrossFit(S.permutation_folds(len(y)), weight=w))
    return pl.r_squared(y, oof, w)


def nameability_curve(fr: S.ProbeFrame, out_dir: Path) -> dict:
    """Both CV fits on the nameable blocks added one at a time, for each label's
    label and the encoder's fidelity prediction of it; the curve is also
    pickled into ``out_dir``."""
    targets = {}
    for label_name in LABELS:
        y, w, have = fr.label(label_name)
        targets[f"{label_name} — label"] = (y, w, have, label_name)
        targets[f"{label_name} — encoder (fidelity pred)"] = (
            np.asarray(fr.pred_f[label_name], float), w, have, label_name)

    rows = []
    blocks = S.nameable_blocks(fr.join)
    for tname, (y, w, have, _) in targets.items():
        cols: list[tuple[str, np.ndarray]] = []
        for bname, block in blocks:
            cols += block
            cat = S.categorical_indices(cols)
            X = np.column_stack([c for _, c in cols])[have]
            data = CvData(X, y[have], w[have], cat)
            r_gbm = cv_r2(data, model="gbm")
            r_lin = cv_r2(data, model="linear")
            rows.append({"target": tname, "block": bname, "k": len(cols),
                         "gbm_cv_r2": r_gbm, "lin_cv_r2": r_lin, "n": int(have.sum())})
            print(f"{tname:42s} {bname:28s} k={len(cols):3d} gbm={r_gbm:.4f} "
                  f"lin={r_lin:.4f}", flush=True)
    curve = pd.DataFrame(rows)
    curve.to_pickle(out_dir / "s_r18_curve.pkl")

    out = {"curve": curve.to_dict("records")}
    pf, ph = fr.pf, fr.ph
    out["reference"] = {
        "equivalence_class_text_explainable_vs_members": EXPLAINABLE_VS_MEMBERS,
        "honest_validation_r2_play_score": ph.probes["play_score"].metrics["validation_r2"],
        "honest_validation_r2_played_rate": ph.probes["played_rate"].metrics["validation_r2"],
        "fidelity_insample_r2_play_score": pf.probes["play_score"].metrics["in_sample_r2"],
        "fidelity_insample_r2_played_rate": pf.probes["played_rate"].metrics["in_sample_r2"],
    }
    # variance budget: how much of the *label* variance the encoder's taste itself carries
    for y, w, have, label_name in list(targets.values())[::2]:
        p = np.asarray(fr.pred_f[label_name], float)
        out[f"budget_{label_name}"] = {"var_label": weighted_var(y[have], w[have]),
                                 "var_encoder_taste": weighted_var(p[have], w[have])}
    return out


@dataclass(frozen=True)
class LabelSplit:
    """One label's values and weight, and the training and validation rows that carry it."""

    y: np.ndarray
    w: np.ndarray
    tr: np.ndarray
    va: np.ndarray


@dataclass(frozen=True)
class FeatureModel:
    """A feature matrix, how it is fitted (``gbm``, ``lin`` or ``ridge``) and,
    for a GBM, its categorical columns."""

    X: np.ndarray
    kind: str
    cat: list[int]


def _predict_split(v: FeatureModel, h: LabelSplit) -> tuple[np.ndarray, np.ndarray]:
    """The variant fitted on the training rows, predicted on training and validation."""
    X, tr, va = v.X, h.tr, h.va
    if v.kind == "gbm":
        g = S.gbm(300, 0.08, 0.12, v.cat)
        g.fit(X[tr], h.y[tr], sample_weight=h.w[tr])
        return g.predict(X[tr]), g.predict(X[va])
    if v.kind == "lin":
        Xa = np.column_stack([np.ones(len(X)), X])
        b = wls(Xa[tr], h.y[tr], h.w[tr]).beta
        return Xa[tr] @ b, Xa[va] @ b
    _, _, coef, b0 = pl.ridge_fit_eval(
        pl.RidgeSplit(X[tr], h.y[tr], X[va], h.y[va], h.w[tr]))
    return X[tr] @ coef + b0, X[va] @ coef + b0


def _feature_models(emb: np.ndarray, F: np.ndarray, cat: list[int]) -> dict[str, FeatureModel]:
    return {
        "nameable features (GBM)": FeatureModel(F, "gbm", cat),
        "nameable features (linear)": FeatureModel(F, "lin", cat),
        "512-d embedding (ridge probe)": FeatureModel(emb, "ridge", cat),
        "embedding + nameable features (GBM)": FeatureModel(
            np.column_stack([emb, F]), "gbm", [c + emb.shape[1] for c in cat]),
    }


def same_split(fr: S.ProbeFrame) -> dict:
    """The nameable features, the embedding and their union, all fitted on the
    encoder's training split and scored on its validation split."""
    cols = [c for _, block in S.nameable_blocks(fr.join) for c in block]
    cat = S.categorical_indices(cols)
    F = np.column_stack([c for _, c in cols])
    models = _feature_models(fr.emb, F, cat)
    rows = []
    for label_name in LABELS:
        y, w, have = fr.label(label_name)
        h = LabelSplit(y, w, have & fr.training, have & fr.validation)
        for vname, v in models.items():
            p_tr, p_va = _predict_split(v, h)
            rows.append([label_name, vname, int(h.tr.sum()), int(h.va.sum()),
                         f"{pl.r_squared(y[h.tr], p_tr, w[h.tr]):.4f}",
                         f"{pl.r_squared(y[h.va], p_va, w[h.va]):.4f}"])
            print(rows[-1], flush=True)
    return {"n_features": len(cols), "same_split": rows}


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    fr = S.ProbeFrame(pl.EncoderPaths.from_args(args))
    out = nameability_curve(fr, args.out_dir)
    write_json(args.out_dir / "s_r18.json", out, indent=1)
    print(json.dumps(out["reference"], indent=1))
    write_json(args.out_dir / "s_r18b.json", same_split(fr), indent=1)


if __name__ == "__main__":
    sys.exit(main())
