"""Derived statistics for the R1/R2 report.

Two things the per-probe scripts could not compute in place:

* R1a's survival ratios (degraded validation R² as a fraction of the control's).
* R1c's *paired null-adjusted* flip effect — the placebo families are not
  mean-zero, so the honest statistic is ``mean(Δflip − Δnull)`` over the
  cards carrying both.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _lib.probe_run import add_out_dir_argument, run_probe  # noqa: E402
from _lib.stats import Resample, bootstrap_ci  # noqa: E402

SD = pl.SD["play_score"]


def r1a(args: argparse.Namespace) -> None:
    agg = pd.read_csv(args.r1a_r2_agg)
    base = agg[agg["condition"] == "none"].set_index("label")["validation_r2"]
    agg["survival"] = [row.validation_r2 / base[row.label] for row in agg.itertuples()]
    piv = agg.pivot(index="label", columns="condition", values="validation_r2").round(4)
    surv = agg.pivot(index="label", columns="condition", values="survival").round(3)
    print("=== R1a validation R² by condition\n", piv.to_string())
    print("\n=== R1a survival (fraction of control validation R²)\n", surv.to_string())
    piv.to_csv(args.out_dir / "r1a_validation_r2_table.csv")
    surv.to_csv(args.out_dir / "r1a_survival_table.csv")

    shift = pd.read_csv(args.r1a_pred_shift)
    s = (shift.groupby(["condition", "label"])
              .agg(mean_abs_delta=("mean_abs_delta", "mean"),
                   median_abs_delta=("median_abs_delta", "mean"),
                   pearson_vs_base=("pearson_vs_base", "mean"))
              .reset_index())
    s["mean_abs_delta_sd"] = np.where(
        s["label"] == "played_rate", s["mean_abs_delta"] / pl.SD["played_rate"],
        s["mean_abs_delta"] / SD)
    s.to_csv(args.out_dir / "r1a_pred_shift_table.csv", index=False)
    print("\n=== R1a fidelity-probe prediction shift\n",
          s[s["label"].isin(["play_score", "played_rate", "cast_lift"])]
          .round(4).to_string(index=False))


def r1c(args: argparse.Namespace) -> None:
    v = pd.read_csv(args.r1c_variants)
    rows = []
    for family, sub in v.groupby("family"):
        base = sub[sub["variant"] == "base"].set_index("row")["play_score"]
        flip = sub[sub["variant"] == "flip"].set_index("row")["play_score"]
        d_flip = (flip - base.loc[flip.index])
        for variant in sorted(sub["variant"].unique()):
            if not variant.startswith("null_"):
                continue
            nv = sub[sub["variant"] == variant].set_index("row")["play_score"]
            common = nv.index.intersection(flip.index)
            if len(common) < 5:
                continue
            d_null = (nv.loc[common] - base.loc[common])
            adj = (d_flip.loc[common] - d_null).to_numpy()
            lo, hi = bootstrap_ci(adj, Resample(seed=5))
            try:
                _, p = wilcoxon(adj, alternative="less")
            except ValueError:
                p = float("nan")
            rows.append({
                "family": family, "null": variant, "n": len(common),
                "flip_mean_sd": float(d_flip.loc[common].mean() / SD),
                "null_mean_sd": float(d_null.mean() / SD),
                "adjusted_mean_sd": float(adj.mean() / SD),
                "adj_ci_lo": lo / SD,
                "adj_ci_hi": hi / SD,
                "frac_adj_negative": float((adj < 0).mean()),
                "wilcoxon_p_less": float(p),
            })
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "r1c_null_adjusted.csv", index=False)
    print("\n=== R1c null-adjusted flip effect (label SD of play_score)\n",
          out.round(4).to_string(index=False))


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r1a-r2-agg", type=Path, required=True,
                    help="r1a_shuffle_r2_agg.csv (r1a_shuffle.py).")
    ap.add_argument("--r1a-pred-shift", type=Path, required=True,
                    help="r1a_shuffle_pred_shift.csv (r1a_shuffle.py).")
    ap.add_argument("--r1c-variants", type=Path, required=True,
                    help="r1c_variants.csv (r1c_scope_negation.py).")
    add_out_dir_argument(ap)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    r1a(args)
    r1c(args)


if __name__ == "__main__":
    sys.exit(main())
