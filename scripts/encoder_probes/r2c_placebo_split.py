"""R2c — is the encoder more brittle on cards it was trained on?

Matched pairs of encoder-training and encoder-validation cards (same ability-line
count, same total line count, nearest ``log n_in_deck``), each carrying at
least two ability lines so ``swap_ability_lines`` applies. Every placebo
edit is re-encoded and read off the fidelity/weighted ``play_score``
probe; if the *training* half's predictions move more under a
meaning-preserving rewrite, the encoder is keying on the exact text
fingerprint of the cards it memorised.

Outputs ``r2c_*.csv`` + ``r2c_summary.json`` in ``--out-dir``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_common as cc  # noqa: E402
import probe_lib as pl  # noqa: E402
from _lib.probe_run import run_probe  # noqa: E402
from _lib.stats import match_without_replacement  # noqa: E402

N_PAIRS = 500
SEED = 31337
N_BOOT = 4000
SD_PLAY_SCORE = pl.SD["play_score"]
SD_PLAYED_RATE = pl.SD["played_rate"]
# The pair-matching features and their weights: log n_in_deck, ability lines, lines.
MATCH_WEIGHTS = np.array([1.0, 3.0, 1.0])
PLACEBO_EDITS = ("swap_static", "subtype_swap", "swap_ability_lines")
# The fewest edited cards of one split an edit's statistics are computed over.
MIN_EDITED = 5


def match_features(join: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Per row: log(1 + n_in_deck), its ability-line count and its line count."""
    return np.column_stack([
        np.log1p(join["n_in_deck"].to_numpy(float)[rows]),
        join["n_ability_lines"].to_numpy(float)[rows],
        join["n_lines"].to_numpy(float)[rows],
    ])


def match_pairs(join: pd.DataFrame, is_training: np.ndarray,
                is_validation: np.ndarray) -> list[tuple]:
    """``(validation row, training row, distance)``: up to ``N_PAIRS`` sampled
    validation cards,
    each matched to its own nearest training card."""
    rng = np.random.default_rng(SEED)
    validation_idx = rng.choice(np.flatnonzero(is_validation),
                                min(N_PAIRS, int(is_validation.sum())), replace=False)
    training_pool = np.flatnonzero(is_training)
    return [(int(validation_idx[q]), int(training_pool[k]), d) for q, k, d in
            match_without_replacement(match_features(join, validation_idx),
                                      match_features(join, training_pool), MATCH_WEIGHTS)]


def pair_variants(pairs: list[tuple], texts: list[str], freq) -> list[pl.Variant]:
    """Each paired card's base text and its placebo edits, ``family`` its split."""
    specs: list[pl.Variant] = []
    for vi, ti, _ in pairs:
        for split, idx in (("validation", vi), ("training", ti)):
            base = pl.Variant(split, idx, "base", texts[idx])
            specs.append(base)
            specs += pl.placebo_variants(base, freq)
    return specs


def match_balance(join: pd.DataFrame, pairs: list[tuple]) -> dict:
    balance = {}
    for split in ("training", "validation"):
        rows = [p[1] if split == "training" else p[0] for p in pairs]
        balance[split] = {
            "median_n_in_deck": float(join["n_in_deck"].iloc[rows].median()),
            "mean_n_ability_lines": float(join["n_ability_lines"].iloc[rows].mean()),
            "mean_n_lines": float(join["n_lines"].iloc[rows].mean()),
        }
    return balance


def abs_shift(s: pd.DataFrame, base: pd.DataFrame, column: str) -> np.ndarray:
    """|edited − base| of ``column`` per edited card."""
    return np.abs(s[column].to_numpy() - base.loc[s["row"], column].to_numpy())


def split_stats(d: np.ndarray, dp: np.ndarray) -> dict:
    """One split's |shift| of ``play_score`` (``d``) and ``played_rate`` (``dp``)."""
    return {
        "n": int(len(d)),
        "median_abs_delta": float(np.median(d)),
        "median_abs_delta_sd_units": float(np.median(d) / SD_PLAY_SCORE),
        "mean_abs_delta_sd_units": float(d.mean() / SD_PLAY_SCORE),
        "p95_abs_delta_sd_units": float(np.percentile(d, 95) / SD_PLAY_SCORE),
        "played_rate_median_abs_sd_units": float(np.median(dp) / SD_PLAYED_RATE),
    }


def median_ratio_ci(tr: np.ndarray, va: np.ndarray) -> list[float]:
    """Bootstrap CI of median(tr)/median(va), both halves resampled per draw."""
    rng = np.random.default_rng(7)
    draws = (np.median(tr[rng.integers(0, len(tr), (N_BOOT, len(tr)))], axis=1)
             / np.median(va[rng.integers(0, len(va), (N_BOOT, len(va)))], axis=1))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def training_vs_validation(tr: np.ndarray, va: np.ndarray) -> dict:
    _, p = mannwhitneyu(tr, va, alternative="two-sided")
    return {"mannwhitney_p_two_sided": float(p),
            "ratio_training_over_validation_median": float(np.median(tr) / np.median(va)),
            "ratio_ci95": median_ratio_ci(tr, va)}


def edit_stats(frame: pd.DataFrame, base: pd.DataFrame, edit: str) -> tuple[dict, list[dict]]:
    """One placebo edit's per-split statistics and, when both splits have
    them, the training-vs-validation comparison; with the edit's table rows."""
    sub = frame[frame["edit"] == edit]
    entry: dict = {}
    samples = {}
    rows = []
    for split in ("training", "validation"):
        s = sub[sub["split"] == split]
        if len(s) < MIN_EDITED:
            continue
        samples[split] = abs_shift(s, base, "play_score")
        entry[split] = split_stats(samples[split], abs_shift(s, base, "played_rate"))
        rows.append({"edit": edit, "split": split, **entry[split]})
    if len(samples) == 2:
        entry.update(training_vs_validation(samples["training"], samples["validation"]))
    return entry, rows


def main() -> int | None:
    args = pl.probe_parser(__doc__, encoder=True).parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    paths = pl.EncoderPaths.from_args(args)
    join = pl.load_frame(paths, features=False, text=True)
    texts = ["\n".join(cc.lines(t)) for t in join["text"]]
    join["n_lines"] = [len(cc.lines(t)) for t in texts]
    join["n_ability_lines"] = [len(cc.ability_lines(t)) for t in texts]

    ok = (join["n_ability_lines"] >= 2).to_numpy()
    is_training = (join["split"] == "training").to_numpy() & ok
    is_validation = (join["split"] == "validation").to_numpy() & ok
    print(f"eligible: {is_training.sum()} training / {is_validation.sum()} validation", flush=True)
    pairs = match_pairs(join, is_training, is_validation)
    print(f"matched {len(pairs)} pairs", flush=True)

    freq = pl.subtype_frequencies(paths.cards_path, paths.subtype_cache)
    frame = pl.score_variants(paths, pair_variants(pairs, texts, freq), join,
                              distance=False).rename(columns={"family": "split", "variant": "edit"})
    frame.insert(4, "n_in_deck", join["n_in_deck"].iloc[frame["row"]].astype(int).to_numpy())
    frame.to_csv(paths.out_dir / "r2c_variants.csv", index=False)

    base = frame[frame["edit"] == "base"].set_index("row")
    out: dict = {"n_pairs": len(pairs), "label_sd_play_score": SD_PLAY_SCORE,
                 "match_balance": match_balance(join, pairs)}
    rec_rows = []
    for edit in PLACEBO_EDITS:
        out[edit], rows = edit_stats(frame, base, edit)
        rec_rows += rows

    pd.DataFrame(rec_rows).to_csv(paths.out_dir / "r2c_placebo_by_split.csv", index=False)
    pl.write_summary(out, paths.out_dir / "r2c_summary.json")


if __name__ == "__main__":
    sys.exit(main())
