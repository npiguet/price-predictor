"""T7 A, builder fingerprint (H-fingerprint): does the scorer's score track
which builder family made a deck, beyond the deck's mean card quality?"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import auc, logistic_irls, pearson, sigmoid, spearman
from scorer_probes.t7_artifacts_parts.common import SEED, resid

FORGE_FAMILY = ("forge-best", "forge-3sub", "forge-8sub")
GEN_FAMILY = ("gen3-128", "gen3-256", "gen4-256", "gen4-512", "gen5")
FP_FEATURES = ["n_cards", "n_colors", "n_creatures", "avg_mv",
               "primary_pip_share", "n_nonbasic_lands"]
# The two size features: together they give the nonland card count, the giveaway.
SIZE_FEATURES = ("n_cards", "n_nonbasic_lands")
MIN_ROWS = 50           # complete rows the fit needs
UNSATURATED_FLOOR = 0.05  # below this share of unsaturated P_hat, the fit separates perfectly


def load_t0(path: Path, limit: int | None = None) -> list[dict]:
    """t0_decks.csv rows; a seeded random subsample when limited.

    The file is ordered by source match file, so the first N rows are all one
    era's builders -- limiting has to sample, not truncate.
    """
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit and limit < len(rows):
        rng = np.random.default_rng([SEED, 0])
        pick = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[i] for i in sorted(pick)]
    return rows


def _mode(values: np.ndarray) -> int:
    return int(Counter(values.tolist()).most_common(1)[0][0])


def _size_signature(sub: list[dict]) -> dict:
    nc = np.array([int(r["n_cards"]) for r in sub])
    ns = np.array([int(r["n_nonlands"]) for r in sub])
    return {
        "n": len(sub),
        "n_cards_mean": float(nc.mean()),
        "n_cards_mode": _mode(nc),
        "share_cards_le22": float((nc <= 22).mean()),
        "n_nonlands_mean": float(ns.mean()),
        "n_nonlands_mode": _mode(ns),
        "share_nonlands_le22": float((ns <= 22).mean()),
        "n_nonlands_hist": {int(k): int(v) for k, v in
                          sorted(Counter(ns.tolist()).items())[:40]},
    }


def method_sizes(rows: list[dict]) -> dict[str, dict]:
    """Per builder method, the nonbasic card and nonland card count signature."""
    by_method: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
    per_method = {m: _size_signature(by_method[m]) for m in sorted(by_method)}
    print("\n### Nonbasic card / nonland card counts by builder method\n")
    print_table(["method", "n", "n_cards mean", "n_cards mode", "share n_cards<=22",
                 "n_nonlands mean", "n_nonlands mode", "share n_nonlands<=22"],
                [[m, r["n"], f"{r['n_cards_mean']:.2f}", r["n_cards_mode"],
                  f"{100 * r['share_cards_le22']:.1f}%", f"{r['n_nonlands_mean']:.2f}",
                  r["n_nonlands_mode"], f"{100 * r['share_nonlands_le22']:.1f}%"]
                 for m, r in per_method.items()])
    print("\n(n_cards counts NONBASIC cards only, so basics are excluded from "
          "both columns; n_nonlands strips nonbasic lands too.)")
    return per_method


@dataclass(frozen=True)
class Partials:
    """A measure's raw correlation with the score and its partials given the
    mean card quality, then quality plus creature and colour counts."""

    raw: float
    partial_msp: float
    partial_all: float
    spearman_raw: float | None = None

    def print(self, header: str, subject: str) -> None:
        rows = [[f"{subject}, raw", fmt(self.raw)]]
        if self.spearman_raw is not None:
            rows.append([f"{subject}, spearman", fmt(self.spearman_raw)])
        rows += [[f"{subject}, partial | mean_play_score", fmt(self.partial_msp)],
                 [f"{subject}, partial | mean_play_score + n_creatures + n_colors",
                  fmt(self.partial_all)]]
        print_table([header, "pearson"], rows)


def _column(rows: list[dict], col: str) -> np.ndarray:
    return np.array([float(r[col]) for r in rows])


@dataclass(frozen=True)
class FingerprintData:
    """The complete rows, their family (1 = gen), score, mean card quality
    (``msp``) and the three controls (quality, creatures, colours)."""

    rows: list[dict]
    y: np.ndarray
    score: np.ndarray
    msp: np.ndarray
    controls: np.ndarray

    @classmethod
    def of(cls, rows: list[dict]) -> FingerprintData:
        y = np.array([1.0 if r["method"] in GEN_FAMILY else 0.0 for r in rows])
        score, msp, n_creat, n_col = (_column(rows, c) for c in
                                      ("score", "mean_play_score", "n_creatures", "n_colors"))
        return cls(rows, y, score, msp, np.column_stack([msp, n_creat, n_col]))

    def partials(self, target: np.ndarray, with_spearman: bool = False) -> Partials:
        return Partials(pearson(self.score, target),
                        pearson(resid(self.score, self.msp), resid(target, self.msp)),
                        pearson(resid(self.score, self.controls), resid(target, self.controls)),
                        spearman(self.score, target) if with_spearman else None)


def _print_fit(data: FingerprintData, feats: list[str], tag: str, fit: dict) -> None:
    y = data.y
    print(f"\n### Fingerprint classifier [{tag}]  (y=1 is the gen family)\n")
    print(f"rows: {len(data.rows)}  gen={int(y.sum())}  "
          f"forge={int((1 - y).sum())}")
    print(f"features: {', '.join(feats)} (standardized, L2 lambda=1e-3)")
    print(f"AUC(P_hat(gen) vs family) = {fmt(fit['auc_gen'])}   "
          f"accuracy@0.5 = {fmt(fit['acc_at_half'])}   "
          f"share of P_hat strictly inside (0.01, 0.99) = {fmt(fit['share_unsaturated'], 3)}")
    print()
    print_table(["feature", "standardized coef"],
                [[f, f"{c:+.4f}"] for f, c in zip(["(intercept)"] + feats,
                                                  fit["coef_standardized"].values())])


def fit_fingerprint(data: FingerprintData, feats: list[str], tag: str) -> dict:
    """Recover the builder family from ``feats`` and correlate the score with it."""
    Xr = np.array([[float(r[c]) for c in feats] for r in data.rows])
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1.0
    X = np.column_stack([np.ones(len(Xr)), (Xr - mu) / sd])
    w = logistic_irls(X, data.y, lam=1e-3)
    p_gen = sigmoid(X @ w)
    fit = {
        "features": feats, "auc_gen": auc(data.y, p_gen),
        "acc_at_half": float(((p_gen > 0.5) == (data.y > 0.5)).mean()),
        "share_unsaturated": float(np.mean((p_gen > 0.01) & (p_gen < 0.99))),
        "coef_standardized": dict(zip(["intercept"] + feats, w.tolist())),
        "feature_mean": dict(zip(feats, mu.tolist())),
        "feature_std": dict(zip(feats, sd.tolist())),
    }
    _print_fit(data, feats, tag, fit)
    part = data.partials(p_gen, with_spearman=True)
    print()
    part.print("relation", "score vs P_hat(gen)")
    return {**fit, "pearson_score_phat": part.raw, "spearman_score_phat": part.spearman_raw,
            "partial_corr_ctrl_msp": part.partial_msp,
            "partial_corr_ctrl_msp_creat_colors": part.partial_all}


def _complete(row: dict, cols: list[str]) -> bool:
    """Whether every column of ``cols`` holds a number (not NaN)."""
    try:
        vals = [float(row[c]) for c in cols]
    except (ValueError, KeyError):
        return False
    return not any(v != v for v in vals)


def complete_rows(rows: list[dict]) -> list[dict]:
    """The rows of either builder family with every feature, score and quality."""
    cols = FP_FEATURES + ["score", "mean_play_score"]
    families = FORGE_FAMILY + GEN_FAMILY
    return [r for r in rows if r["method"] in families and _complete(r, cols)]


def _print_saturation_note(main_fit: dict) -> None:
    if main_fit["share_unsaturated"] >= UNSATURATED_FLOOR:
        return
    print("\nNOTE: the specified feature set separates the two families "
          "perfectly (AUC "
          f"{fmt(main_fit['auc_gen'], 3)}), because n_cards minus "
          "n_nonbasic_lands is the nonland card count and every generated deck "
          "has exactly 23 nonland cards\nwhile no Forge-built deck does. P_hat is therefore "
          "a saturated copy of the family label,\nand its partial "
          "correlation with score equals the label's. The size-free "
          "control\nfit is the informative one: it measures how much of "
          "the builder signature survives\nin deck SHAPE alone.")


def probe_a(rows: list[dict]) -> dict:
    banner("A -- BUILDER FINGERPRINT (H-fingerprint)")
    per_method = method_sizes(rows)
    keep = complete_rows(rows)
    if len(keep) < MIN_ROWS:
        print("\n(too few complete rows for the fingerprint fit)")
        return {"per_method": per_method, "n_rows": len(keep)}

    data = FingerprintData.of(keep)
    r_score_msp = pearson(data.score, data.msp)
    print("\n### Score vs recovered builder identity")
    print(f"\nreference: pearson(score, mean_play_score) = {fmt(r_score_msp)}")
    main_fit = fit_fingerprint(data, FP_FEATURES, "specified 6 features")

    # The two size features encode n_nonlands (= n_cards - n_nonbasic_lands),
    # which is exactly 23 for every generated deck and never 23 for a Forge-built deck, so
    # the specified fit is linearly separable and P_hat saturates at 0/1. The
    # size-free refit asks whether the families are still distinguishable --
    # and whether the score still tracks them -- once that giveaway is gone.
    shape_feats = [f for f in FP_FEATURES if f not in SIZE_FEATURES]
    shape_fit = fit_fingerprint(data, shape_feats, "size-free control")

    # Direct reference: correlation with the true family label.
    label = data.partials(data.y)
    print()
    label.print("relation (true family label, not P_hat)", "score vs is_gen_family")

    _print_saturation_note(main_fit)
    print("\nA large partial correlation means the scorer separates the two "
          "builder families\nby something other than the average empirical "
          "quality of the cards they picked --\ni.e. it has learned the "
          "builders' signatures, which are corpus artifacts.")

    return {
        "per_method": per_method,
        "n_rows": len(keep),
        "n_gen": int(data.y.sum()),
        "n_forge": int((1 - data.y).sum()),
        "pearson_score_mean_play_score": r_score_msp,
        "fit_specified": main_fit,
        "fit_size_free": shape_fit,
        "true_label": {"pearson_raw": label.raw,
                       "partial_ctrl_msp": label.partial_msp,
                       "partial_ctrl_msp_creat_colors": label.partial_all},
    }
