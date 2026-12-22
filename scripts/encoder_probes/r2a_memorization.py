"""R2a/R2b — memorization vs generalization, decomposed.

R2a splits the fidelity-vs-honest gap into its two causes. A probe fitted
on a random **half** of the encoder's own training set is evaluated on
(i) the other half of the training set and (ii) the encoder's validation set. Both are
probe-honest, so (i) − (ii) is *encoder* memorization and fidelity_cv −
(i) is probe overfit. Reported per label and per ``n_in_deck`` decile,
and normalised by the label's split-half reliability at that n (from
``l_report.md`` §f) into a fraction-of-explainable.

R2b characterises the 171 identical-text equivalence classes against the
corpus (mana value, type mix, line count) so the ≤0.515 text-explainable
bound can be quoted with its representativeness caveat.

Outputs ``r2a_*.csv`` + ``r2ab_summary.json`` in ``--out-dir``.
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
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _domain.card import Card  # noqa: E402
from _lib.jsonio import write_json  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from probe_lib import r_squared as wr2  # noqa: E402

# The labels R2a decomposes: every label but the five colour lifts.
NON_COLOUR_LABELS = tuple(h for h in pl.LABEL_NAMES if not h.startswith("color_lift"))
SEED = 2024
N_DECILES = 10
MIN_DECILE_CARDS = 30   # labelled cards a decile cell's statistics are computed over
REPRESENTATIVENESS_COLUMNS = ["mv", "n_lines", "n_ability_lines", "is_creature", "is_land",
                              "is_instant_sorcery", "n_in_deck"]

# Spearman-Brown split-half reliability of play_score by min-half observation
# count: l_report.md §f of the record's battery
# (experiments/2026-08-28-encoder-preferences.md; the report is not kept).
# Halves are ~n_in_deck/2 each, so the bucket edges are doubled to land on the
# n_in_deck scale.
RELIABILITY_BUCKETS = [
    (50, 200, 0.533), (200, 500, 0.731), (500, 1000, 0.797),
    (1000, 2000, 0.818), (2000, 6000, 0.877), (6000, np.inf, 0.933),
]
RELIABILITY_PLAYED_RATE = 0.988  # the same report, corpus-wide; the label is nearly noise-free


def reliability_at(n: float) -> float:
    for lo, hi, r in RELIABILITY_BUCKETS:
        if lo <= n < hi:
            return r
    return RELIABILITY_BUCKETS[0][2] if n < 50 else RELIABILITY_BUCKETS[-1][2]


def resid_sd(y, pred, w):
    return float(np.sqrt((w * (y - pred) ** 2).sum() / w.sum()))


@dataclass(frozen=True)
class Splits:
    """The encoder's training and validation rows, the random half of the training set the half
    probe is fitted on, and the other half of the training set it is scored on."""

    is_training: np.ndarray
    is_validation: np.ndarray
    half: np.ndarray
    training_other_half: np.ndarray

    @classmethod
    def draw(cls, join: pd.DataFrame) -> Splits:
        is_training = (join["split"] == "training").to_numpy()
        rng = np.random.default_rng(SEED)
        half = np.zeros(len(join), dtype=bool)
        tr_idx = np.flatnonzero(is_training)
        half[rng.choice(tr_idx, len(tr_idx) // 2, replace=False)] = True
        is_validation = (join["split"] == "validation").to_numpy()
        return cls(is_training, is_validation, half, is_training & ~half)


def n_in_deck_deciles(n_in_deck: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(edges, decile)``: the decile edges of ``n_in_deck`` over the whole
    joined corpus (open at both ends) and each row's decile, 0-based."""
    edges = np.quantile(n_in_deck, np.linspace(0, 1, N_DECILES + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges, np.clip(np.digitize(n_in_deck, edges[1:-1]), 0, N_DECILES - 1)


def fit_half_probe(emb: np.ndarray, label: pl.Label, fit: np.ndarray) -> tuple[float, np.ndarray]:
    """``(alpha, predictions over every row)`` of a weighted ridge probe fitted on ``fit``."""
    alpha, _, coef, b = pl.ridge_fit(emb[fit], label.y[fit], label.w[fit])
    return alpha, emb @ coef + b


@dataclass(frozen=True)
class LabelFit:
    """One label's values and every row's prediction by the half probe, the
    honest probe and the fidelity probe; ``fit`` is the half probe's rows."""

    label: pl.Label
    fit: np.ndarray
    alpha: float
    half: np.ndarray
    honest: np.ndarray
    fidelity: np.ndarray

    def r2(self, pred: np.ndarray, mask: np.ndarray) -> float:
        return wr2(self.label.y[mask], pred[mask], self.label.w[mask])

    def resid_sd(self, mask: np.ndarray) -> float:
        return resid_sd(self.label.y[mask], self.half[mask], self.label.w[mask])


def fit_label(emb: np.ndarray, label: pl.Label, splits: Splits,
             probes: tuple[pl.LabelProbe, pl.LabelProbe]) -> LabelFit:
    """The half probe fitted on the labelled fit half; ``probes`` is the
    label's ``(honest, fidelity)`` probe."""
    fit = splits.half & label.have
    alpha, pred_half = fit_half_probe(emb, label, fit)
    honest, fidelity = (probe.predict(emb) for probe in probes)
    return LabelFit(label, fit, alpha, pred_half, honest, fidelity)


def label_record(hf: LabelFit, splits: Splits, fidelity_cv_r2: float) -> dict:
    """The half probe's R² and residual SD on each group, the honest probe's
    training and validation R², and the two gaps they decompose into."""
    have = hf.label.have
    groups = {"training_other_half": splits.training_other_half & have,
              "validation": splits.is_validation & have,
              "fit_half": hf.fit}
    rec: dict = {"alpha_half_probe": float(hf.alpha)}
    for gname, mask in groups.items():
        rec[f"halfprobe_r2_{gname}"] = hf.r2(hf.half, mask)
        rec[f"halfprobe_residsd_{gname}"] = hf.resid_sd(mask)
    rec["honest_r2_training"] = hf.r2(hf.honest, splits.is_training & have)
    rec["honest_r2_validation"] = hf.r2(hf.honest, splits.is_validation & have)
    rec["fidelity_cv_r2"] = fidelity_cv_r2
    rec["encoder_memorization_gap"] = (rec["halfprobe_r2_training_other_half"]
                                       - rec["halfprobe_r2_validation"])
    rec["probe_overfit_gap"] = rec["fidelity_cv_r2"] - rec["halfprobe_r2_training_other_half"]
    return rec


def add_half_probe_cells(rec: dict, hf: LabelFit, splits: Splits, in_d: np.ndarray) -> None:
    """The half probe on the decile's other training half and validation cards, each
    as a fraction of the decile's explainable variance."""
    for gname, base in (("training_other_half", splits.training_other_half),
                        ("validation", splits.is_validation)):
        m = in_d & base & hf.label.have
        if m.sum() < MIN_DECILE_CARDS:
            continue
        rec[f"r2_{gname}"] = hf.r2(hf.half, m)
        rec[f"residsd_{gname}"] = hf.resid_sd(m)
        rec[f"n_{gname}"] = int(m.sum())
        rec[f"frac_explainable_{gname}"] = rec[f"r2_{gname}"] / rec["reliability"]


@dataclass(frozen=True)
class Decile:
    """One ``n_in_deck`` decile: its 0-based index, its rows and their ``n_in_deck``."""

    index: int
    rows: np.ndarray
    n_in_deck: np.ndarray


def decile_record(label_name: str, hf: LabelFit, splits: Splits, decile: Decile) -> dict:
    """One ``n_in_deck`` decile's row of ``r2a_decile_r2.csv``."""
    in_d = decile.rows
    rec = {"label": label_name, "decile": decile.index + 1,
           "n_lo": float(decile.n_in_deck.min()),
           "n_hi": float(decile.n_in_deck.max()),
           "n_median": float(np.median(decile.n_in_deck))}
    rec["reliability"] = (RELIABILITY_PLAYED_RATE if label_name == "played_rate"
                          else reliability_at(rec["n_median"]))
    add_half_probe_cells(rec, hf, splits, in_d)
    m = in_d & splits.is_validation & hf.label.have
    if m.sum() >= MIN_DECILE_CARDS:
        rec["honest_r2_validation"] = hf.r2(hf.honest, m)
    m = in_d & hf.label.have
    if m.sum() >= MIN_DECILE_CARDS:
        rec["fidelity_r2_all"] = hf.r2(hf.fidelity, m)
    return rec


def card_stats(text: str) -> dict:
    card = Card.of(text)
    return {"n_lines": len(cc.lines(text)), "n_ability_lines": len(cc.ability_lines(text)),
            "is_creature": card.is_creature, "is_land": card.is_land,
            "is_instant_sorcery": card.is_instant or card.is_sorcery}


def class_members_table(join: pd.DataFrame, classes: list[dict]) -> pd.DataFrame:
    """Per card: its text statistics, mana value, ``n_in_deck``, earliest
    rarity and whether it belongs to an equivalence class."""
    member_names = {n for c in classes for n in c["names"]}
    stats = pd.DataFrame([card_stats(t) for t in join["text"]])
    stats.insert(0, "mv", pl.num(join, "mv"))
    stats["name"] = join["name"].to_numpy()
    stats["n_in_deck"] = join["n_in_deck"].to_numpy(float)
    stats["rarity"] = join["first_rarity"].to_numpy()
    stats["in_class"] = stats["name"].isin(member_names)
    return stats


def representativeness(stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(means, rarity mix)``: the corpus against the class members."""
    rep = stats.groupby("in_class")[REPRESENTATIVENESS_COLUMNS].mean().T
    rep.columns = ["corpus", "class_members"]
    rep["diff"] = rep["class_members"] - rep["corpus"]
    rar = (stats.groupby("in_class")["rarity"].value_counts(normalize=True)
           .unstack(0).fillna(0.0))
    rar.columns = ["corpus", "class_members"]
    return rep, rar


def memorization(join: pd.DataFrame, paths: pl.EncoderPaths) -> tuple[dict, pd.DataFrame]:
    """R2a: the summary's split counts, deciles and per-label records, and the decile table."""
    emb = pl.load_embedding_matrix(list(join["name"]), join)
    splits = Splits.draw(join)
    n_in_deck = join["n_in_deck"].to_numpy(float)
    edges, decile = n_in_deck_deciles(n_in_deck)
    honest = pl.load_probes("honest", True, paths.out_dir)
    fidelity = pl.load_probes("fidelity", True, paths.out_dir)
    summary: dict = {"n_fit_half": int(splits.half.sum()),
                     "n_training_other_half": int(splits.training_other_half.sum()),
                     "n_validation": int(splits.is_validation.sum()),
                     "deciles": list(map(float, edges[1:-1]))}
    rows: list[dict] = []
    deciles = [Decile(d, decile == d, n_in_deck[decile == d]) for d in range(N_DECILES)]
    for label_name in NON_COLOUR_LABELS:
        label_probes = (honest.probes[label_name], fidelity.probes[label_name])
        hf = fit_label(emb, pl.label(join, label_name), splits, label_probes)
        summary[label_name] = label_record(hf, splits, fidelity.probes[label_name].metrics["cv_r2"])
        rows += [decile_record(label_name, hf, splits, d) for d in deciles]
    return summary, pd.DataFrame(rows)


def class_summary(join: pd.DataFrame, vocab_path: Path, out_dir: Path) -> tuple[dict, pd.DataFrame]:
    """R2b: are the equivalence classes representative? The summary's ``r2b``
    entry and the means table, with both tables written to ``out_dir``."""
    classes = pl.equivalence_classes(join, vocab_path)
    stats = class_members_table(join, classes)
    rep, rar = representativeness(stats)
    rep.to_csv(out_dir / "r2b_class_representativeness.csv")
    rar.to_csv(out_dir / "r2b_class_rarity.csv")
    return {
        "n_classes": len(classes),
        "n_members": int(stats["in_class"].sum()),
        "variance_min_n_0": pl.variance_decomposition(classes, join),
        "variance_min_n_800": pl.variance_decomposition(classes, join, min_n=800),
        "representativeness": rep.to_dict(),
        "rarity_mix": rar.to_dict(),
    }, rep


def main() -> int | None:
    ap = pl.probe_parser(__doc__)
    pl.add_encoder_arguments(ap, checkpoint=False)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths, text=True)

    summary, dec = memorization(join, paths)
    dec.to_csv(paths.out_dir / "r2a_decile_r2.csv", index=False)
    summary["r2b"], rep = class_summary(join, args.vocab_path, paths.out_dir)
    write_json(paths.out_dir / "r2ab_summary.json", summary)

    print(json.dumps({h: summary[h] for h in NON_COLOUR_LABELS}, indent=2, default=float))
    print()
    print(rep.to_string())
    print()
    print(dec[dec["label"] == "play_score"].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
