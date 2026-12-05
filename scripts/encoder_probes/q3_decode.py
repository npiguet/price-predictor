"""R7 — what the 512-dim embedding encodes of the visible card.

Linear decodability, honest split (ridge fitted on the encoder's own training
cards, scored on its validation cards): mana value, pip count, power,
toughness, P+T, creature-ness, ability-line count, first-printing year and
first-printing rarity. Plus the two follow-ups the C battery set up: where
``{X}`` costs land on the decoded-MV axis, and whether decoded power
collapses past 8 the way the 12/12 counterfactual sweep did.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as pl  # noqa: E402
from _lib.jsonio import write_json  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import auc  # noqa: E402

REG_TARGETS = (
    ("mv", "mana value", None),
    ("pips_total", "coloured pip count", None),
    ("power", "power", "creature"),
    ("toughness", "toughness", "creature"),
    ("p_plus_t", "power + toughness", "creature"),
    ("n_abilities", "ability-line count", None),
    ("first_year", "first-printing year", None),
)
BIN_TARGETS = (
    ("is_creature", "is a creature"),
    ("is_land", "is a land"),
    ("rare_plus", "first printing rare or mythic"),
)


@dataclass(frozen=True)
class DecodeData:
    """What every decodability fit reads: the join, the embeddings, the encoder's
    training and validation masks and the creature mask."""

    join: pd.DataFrame
    emb: np.ndarray
    is_training: np.ndarray
    is_validation: np.ndarray
    creature: np.ndarray

    def split(self, keep: np.ndarray) -> pl.HonestSplit:
        return pl.HonestSplit(self.is_training, self.is_validation, keep)

    def column(self, col: str) -> np.ndarray:
        return pd.to_numeric(self.join[col], errors="coerce").to_numpy(float)


def _regression_targets(data: DecodeData) -> tuple[list[dict], dict]:
    rows, fits = [], {}
    for col, label, gate in REG_TARGETS:
        y = data.column(col)
        keep = np.isfinite(y)
        if gate == "creature":
            keep &= data.creature
        r = pl.honest_ridge(data.emb, y, data.split(keep))
        fits[col] = r
        va = r["validation_mask"]
        rows.append({
            "target": label, "kind": "R2", "n_validation": r["n_validation"],
            "validation_r2": r["validation_r2"], "validation_pearson": r["validation_pearson"],
            "validation_sd": float(np.std(y[va])),
            "resid_sd": float(np.std(y[va] - r["validation_pred"])),
        })
        print("decode", col, round(r["validation_r2"], 4), flush=True)
    return rows, fits


def _binary_targets(data: DecodeData) -> list[dict]:
    rows = []
    for col, label in BIN_TARGETS:
        y = pd.to_numeric(data.join[col], errors="coerce").fillna(0).to_numpy(float)
        r = pl.honest_ridge(data.emb, y, data.split(np.isfinite(y)))
        va = r["validation_mask"]
        rows.append({
            "target": label, "kind": "AUC", "n_validation": r["n_validation"],
            "validation_r2": r["validation_r2"], "validation_pearson": r["validation_pearson"],
            "auc": auc(y[va] > 0.5, r["validation_pred"]),
            "base_rate": float((y[va] > 0.5).mean()),
        })
        print("decode", col, round(r["validation_r2"], 4), flush=True)
    return rows


def _mv_classification(paths: pl.EncoderPaths,
                       mv: np.ndarray, r_mv: dict) -> tuple[dict, pd.DataFrame]:
    """MV as a classification into 0..8+."""
    va = r_mv["validation_mask"]
    mv_true = np.clip(mv[va], 0, 8)
    mv_hat = np.clip(np.round(r_mv["validation_pred"]), 0, 8)
    mv_cls = {
        "n_validation": int(va.sum()),
        "exact_accuracy": float((mv_hat == mv_true).mean()),
        "within_1_accuracy": float((np.abs(mv_hat - mv_true) <= 1).mean()),
        "majority_baseline": float(pd.Series(mv_true).value_counts(normalize=True).max()),
    }
    by_mv = pd.DataFrame({"true": mv_true, "pred": r_mv["validation_pred"][:]}) \
        .groupby("true")["pred"].agg(["count", "mean", "std"]).reset_index()
    by_mv.to_csv(paths.out_dir / "q3_mv_by_class.csv", index=False)
    return mv_cls, by_mv


def _decoded_row(name: str, m: np.ndarray, mv: np.ndarray, decoded: np.ndarray) -> dict:
    return {
        "class": name, "n": int(m.sum()),
        "mean_printed_mv": float(np.mean(mv[m])),
        "mean_decoded_mv": float(np.mean(decoded[m])),
        "mean_gap": float(np.mean(decoded[m] - mv[m])),
        "median_decoded_mv": float(np.median(decoded[m])),
    }


def _x_cost_rows(x_validation: np.ndarray, nox_validation: np.ndarray, mv: np.ndarray,
                 decoded: np.ndarray) -> list[dict]:
    x_rows = [_decoded_row(name, m, mv, decoded)
              for name, m in (("no-X (fit class, MV<=7)", nox_validation),
                              ("{X} cards", x_validation))]
    # {X} cards split by their printed (X=0) MV, each beside the matched
    # no-X control at the same printed MV
    for lo, hi in ((0, 1), (2, 2), (3, 3), (4, 9)):
        m = x_validation & (mv >= lo) & (mv <= hi)
        if m.sum() < 10:
            continue
        band = f"{lo}-{hi}" if lo != hi else f"{lo}"
        x_rows.append(_decoded_row(f"{{X}} with printed MV {band}", m, mv, decoded))
        x_rows.append(_decoded_row(f"  control no-X, MV {band}",
                                   nox_validation & (mv >= lo) & (mv <= hi), mv, decoded))
    return x_rows


def _x_question(paths: pl.EncoderPaths,
                data: DecodeData, mv: np.ndarray) -> tuple[pd.DataFrame, dict, int]:
    """The {X} question: decode MV from a no-X, MV<=7 fit."""
    has_x = pd.to_numeric(data.join["has_x"], errors="coerce").fillna(0).to_numpy(float) > 0
    fit_keep = np.isfinite(mv) & (~has_x) & (mv <= 7)
    r_nox = pl.honest_ridge(data.emb, mv, data.split(fit_keep))
    decoded = data.emb @ r_nox["coef"] + r_nox["intercept"]
    x_validation = has_x & data.is_validation & np.isfinite(mv)
    nox_validation = (~has_x) & data.is_validation & np.isfinite(mv) & (mv <= 7)
    x_table = pd.DataFrame(_x_cost_rows(x_validation, nox_validation, mv, decoded))
    x_table.to_csv(paths.out_dir / "q3_x_cost.csv", index=False)
    return x_table, r_nox, int(x_validation.sum())


def _power_ladder(paths: pl.EncoderPaths, data: DecodeData, r_pw: dict) -> pd.DataFrame:
    """Decoded power vs printed power, real cards, 0..12+."""
    pw = data.column("power")
    pw_pred_all = data.emb @ r_pw["coef"] + r_pw["intercept"]
    m = data.is_validation & data.creature & np.isfinite(pw)
    bins = np.clip(pw[m], 0, 12)
    pw_tab = pd.DataFrame({"printed": bins, "decoded": pw_pred_all[m]}) \
        .groupby("printed")["decoded"].agg(["count", "mean", "std"]).reset_index()
    pw_tab.to_csv(paths.out_dir / "q3_power_ladder.csv", index=False)
    return pw_tab


def main() -> int | None:
    args = pl.probe_parser(__doc__).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths)
    emb = pl.load_embedding_matrix(list(join["name"]), join)
    is_training = (join["split"] == "training").to_numpy()
    is_validation = (join["split"] == "validation").to_numpy()

    join["p_plus_t"] = (pd.to_numeric(join["power"], errors="coerce")
                        + pd.to_numeric(join["toughness"], errors="coerce"))
    join["rare_plus"] = join["first_rarity"].isin(["rare", "mythic"]).astype(float)
    join["first_year"] = pd.to_numeric(join["first_year"], errors="coerce")
    creature = join["is_creature"].fillna(0).to_numpy(float) > 0
    data = DecodeData(join, emb, is_training, is_validation, creature)

    rows, fits = _regression_targets(data)
    rows += _binary_targets(data)
    table = pd.DataFrame(rows)
    table.to_csv(paths.out_dir / "q3_decodability.csv", index=False)

    mv = data.column("mv")
    mv_cls, by_mv = _mv_classification(paths, mv, fits["mv"])
    x_table, r_nox, n_x_validation = _x_question(paths, data, mv)
    pw_tab = _power_ladder(paths, data, fits["power"])

    summary = {"mv_classification": mv_cls,
               "n_x_cards_validation": n_x_validation,
               "mv_nox_fit_validation_r2": r_nox["validation_r2"]}
    write_json(paths.out_dir / "q3_summary.json", summary)
    print(table.round(4).to_string(index=False))
    print(json.dumps(mv_cls, indent=2))
    print(by_mv.round(3).to_string(index=False))
    print(x_table.round(3).to_string(index=False))
    print(pw_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
