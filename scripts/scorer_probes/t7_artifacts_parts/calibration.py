"""T7 C, per-set blind spots and score calibration (H-perset): held-out
gen5-vs-gen4/forge matches, pairwise accuracy by set, and a decile table
mapping the score margin to the empirical win rate."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import logistic_irls, pairwise_correct, sigmoid
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank
from scorer_probes.t7_artifacts_parts.common import SEED, Scoring, quantile_bins

CALIBRATION_BINS = (10, 10)   # at most 10 margin bins (deciles), about 10 matches each
TOP_SETS = 8                  # worst and best sets listed
TOP_CELLS = 12                # largest method-pair x set cells listed
EPS = 1e-12                   # keeps the log-loss finite


@dataclass(frozen=True)
class ScoredMatch:
    """One kept match: its set, the sorted method pair, both decks' bank
    indices and whether side A won (1.0) or lost (0.0)."""

    set_code: str
    pair: str
    ia: int
    ib: int
    a_won: float


def oriented_matches(bank: DeckBank, raw: list) -> tuple[list[ScoredMatch], int, int]:
    """``(matches, dropped, flipped)``: every match with both decks embeddable,
    its sides coin-flipped."""
    rng = np.random.default_rng([SEED, 2])
    recs, dropped, flipped = [], 0, 0
    for m, winner in raw:
        m_a, deck_a, m_b, deck_b = m.method_a, m.deck_a.cards, m.method_b, m.deck_b.cards
        # Side A is systematically the newer builder in this corpus; a seeded
        # coin flip makes the calibration table symmetric around delta=0.
        if rng.random() < 0.5:
            m_a, deck_a, m_b, deck_b = m_b, deck_b, m_a, deck_a
            winner = "B" if winner == "A" else "A"
            flipped += 1
        ia, ib = bank.add(deck_a), bank.add(deck_b)
        if ia is None or ib is None:
            dropped += 1
            continue
        recs.append(ScoredMatch(m.set_code, " vs ".join(sorted((m_a, m_b))), ia, ib,
                                1.0 if winner == "A" else 0.0))
    return recs, dropped, flipped


def _print_spread(spread: dict, min_n: int) -> None:
    print(f"\nspread across qualifying sets: min {spread['min']:.3f}  "
          f"median {spread['median']:.3f}  max {spread['max']:.3f}  "
          f"sd {spread['sd_observed']:.3f}")
    print(f"sd expected from sampling noise alone = {spread['sd_under_null']:.3f} "
          f"(binomial at these n) -> excess sd {spread['sd_excess']:.3f}")
    print(f"a single set at n={min_n} carries +/-"
          f"{2 * np.sqrt(0.25 / min_n):.3f} at 2 SE, so the worst/best "
          "lists above are\nmostly noise unless the excess sd is "
          "comparable to the observed sd.")


def set_spread(elig: dict, min_n: int) -> dict:
    """How far the qualifying sets' accuracies spread beyond binomial noise."""
    if not elig:
        return {}
    accs = np.array([v["acc"] for v in elig.values()])
    ns = np.array([v["n"] for v in elig.values()], dtype=float)
    p_bar = float((accs * ns).sum() / ns.sum())
    sd_null = float(np.sqrt(p_bar * (1 - p_bar) * np.mean(1.0 / ns)))
    sd_obs = float(accs.std())
    excess = float(np.sqrt(max(sd_obs ** 2 - sd_null ** 2, 0.0)))
    spread = {"n_sets": len(accs), "min": float(accs.min()),
              "median": float(np.median(accs)), "max": float(accs.max()),
              "sd_observed": sd_obs, "sd_under_null": sd_null,
              "sd_excess": excess, "weighted_acc": p_bar,
              "se_at_min_n": float(np.sqrt(0.25 / min_n))}
    _print_spread(spread, min_n)
    return spread


def per_set_accuracy(correct: np.ndarray, delta: np.ndarray, sets: list[str],
                     min_n: int) -> tuple[dict, dict, list[str], dict]:
    """``(per_set, eligible, order, spread)``: accuracy by set, the sets with
    ``min_n`` matches worst first, and how far their spread exceeds sampling noise."""
    by_set: dict[str, list[int]] = defaultdict(list)
    for i, sc in enumerate(sets):
        by_set[sc].append(i)
    per_set = {sc: {"n": len(ix), "acc": float(correct[ix].mean()),
                    "mean_abs_delta": float(np.abs(delta[ix]).mean())}
               for sc, ix in by_set.items()}
    elig = {k: v for k, v in per_set.items() if v["n"] >= min_n}
    order = sorted(elig, key=lambda k: elig[k]["acc"])
    print(f"\n### Accuracy by set (n >= {min_n}; {len(elig)} of "
          f"{len(per_set)} sets qualify)\n")

    def side(name: str | None) -> list:
        return [name, elig[name]["n"], fmt(elig[name]["acc"], 3)] if name else ["", "", ""]

    print_table(["rank", "worst set", "n", "acc", "", "best set", "n", "acc"],
                [[i + 1] + side(order[i]) + [""] + side(order[-(i + 1)])
                 for i in range(min(TOP_SETS, len(order)))])
    return per_set, elig, order, set_spread(elig, min_n)


def _calibration_bins(delta: np.ndarray, y: np.ndarray, p_fit: np.ndarray,
                      p_raw: np.ndarray) -> list[dict]:
    return [{"bin": b.index + 1, "lo": b.lo, "hi": b.hi,
             "n": int(b.sel.sum()), "mean_delta": float(delta[b.sel].mean()),
             "emp_p": float(y[b.sel].mean()),
             "fit_p": float(p_fit[b.sel].mean()),
             "raw_sigmoid_p": float(p_raw[b.sel].mean())}
            for b in quantile_bins(delta, *CALIBRATION_BINS)]


def _mean_log_likelihood(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS)))


def calibration(delta: np.ndarray, y: np.ndarray) -> tuple[list[dict], dict]:
    """Decile table of score margin vs empirical win rate, and the Platt fit."""
    a, b = logistic_irls(np.column_stack([np.ones(len(delta)), delta]), y,
                         lam=1e-6)
    p_fit = sigmoid(a + b * delta)
    p_raw = sigmoid(delta)
    calib = _calibration_bins(delta, y, p_fit, p_raw)
    print("\n### Score margin -> win probability (deciles of "
          "delta = s(A) - s(B))\n")
    print_table(["bin", "delta range", "n", "mean delta", "empirical P(A wins)",
                 "fitted sigmoid(a+b*delta)", "raw sigmoid(delta)"],
                [[r["bin"], f"[{r['lo']:+.2f}, {r['hi']:+.2f}]", r["n"],
                  f"{r['mean_delta']:+.3f}", f"{r['emp_p']:.3f}", f"{r['fit_p']:.3f}",
                  f"{r['raw_sigmoid_p']:.3f}"] for r in calib])

    ll = _mean_log_likelihood(y, p_fit)
    ll_raw = _mean_log_likelihood(y, p_raw)
    print(f"\nfitted link: P(A wins) = sigmoid({a:+.4f} + {b:.4f} * delta)  "
          f"-> 1 score point = {100 * (sigmoid(b) - 0.5):+.1f}pp at the "
          "midpoint")
    print(f"mean log-loss  fitted {-ll:.4f}   raw sigmoid(delta) {-ll_raw:.4f} "
          f"  coin flip {0.6931:.4f}")
    print(f"brier          fitted {np.mean((p_fit - y) ** 2):.4f}   "
          f"raw {np.mean((p_raw - y) ** 2):.4f}")
    return calib, {"intercept": float(a), "slope": float(b),
                   "logloss_fitted": -ll, "logloss_raw_sigmoid": -ll_raw,
                   "brier_fitted": float(np.mean((p_fit - y) ** 2)),
                   "brier_raw": float(np.mean((p_raw - y) ** 2))}


def biggest_cells(correct: np.ndarray, sets: list[str], pairs: list[str]) -> list[dict]:
    """Accuracy in the largest method-pair x set cells."""
    by_cell: dict[tuple, list[int]] = defaultdict(list)
    for i, (sc, pr) in enumerate(zip(sets, pairs)):
        by_cell[(pr, sc)].append(i)
    per_cell = [{"pair": pr, "set": sc, "n": len(ix), "acc": float(correct[ix].mean())}
                for (pr, sc), ix in sorted(by_cell.items(), key=lambda kv: -len(kv[1]))
                [:TOP_CELLS]]
    print("\n### Largest method-pair x set cells\n")
    print_table(["method pair", "set", "n", "acc"],
                [[c["pair"], c["set"], c["n"], fmt(c["acc"], 3)] for c in per_cell])
    return per_cell


def per_pair_accuracy(correct: np.ndarray, pairs: list[str]) -> dict[str, dict]:
    out = {}
    for pr in sorted(set(pairs)):
        ix = [i for i, p in enumerate(pairs) if p == pr]
        out[pr] = {"n": len(ix), "acc": float(correct[ix].mean())}
    return out


def _load_matches(bank: DeckBank, match_file: Path, limit: int | None) -> tuple:
    """``(matches, undecided, dropped)``, reporting what was parsed and kept."""
    raw, undecided, malformed = pl.decided_matches(match_file, limit)
    print(f"parsed {len(raw)} decided matches "
          f"({undecided} undecided, {malformed} malformed) from "
          f"{match_file.name}")
    recs, dropped, flipped = oriented_matches(bank, raw)
    print(f"kept {len(recs)} matches ({dropped} dropped for missing "
          f"embeddings, {flipped} orientation-flipped); "
          f"{len(bank.keys)} distinct decks, "
          f"{len(bank.emb) + len(bank.missing)} cards cached")
    return recs, undecided, dropped


def probe_c(scoring: Scoring, match_file: Path, limit: int | None, min_n: int = 30) -> dict:
    banner("C -- PER-SET BLIND SPOTS + SCORE CALIBRATION (H-perset)")
    bank = scoring.bank
    recs, undecided, dropped = _load_matches(bank, match_file, limit)
    if not recs:
        return {}

    print(f"scoring {len(bank.keys)} distinct decks ...")
    s = bank.score_all(scoring.probe, list(range(len(bank.keys))), scoring.chunk)
    delta = np.array([s[r.ia] - s[r.ib] for r in recs])
    y = np.array([r.a_won for r in recs])
    sets = [r.set_code for r in recs]
    pairs = [r.pair for r in recs]
    correct = pairwise_correct(np.where(y > 0.5, delta, -delta))

    print(f"\noverall pairwise accuracy = {fmt(correct.mean())} "
          f"(n={len(correct)}, ties {100 * (delta == 0).mean():.1f}%)")
    per_set, elig, order, spread = per_set_accuracy(correct, delta, sets, min_n)
    per_cell = biggest_cells(correct, sets, pairs)
    per_pair = per_pair_accuracy(correct, pairs)
    calib, platt = calibration(delta, y)
    return {
        "match_file": str(match_file),
        "n_matches": len(recs), "n_dropped": dropped,
        "n_undecided": undecided, "n_distinct_decks": len(bank.keys),
        "overall_acc": float(correct.mean()),
        "tie_rate": float((delta == 0).mean()),
        "min_n_per_set": min_n,
        "per_set": per_set,
        "set_spread": spread,
        "worst_sets": [{"set": k, **elig[k]} for k in order[:TOP_SETS]],
        "best_sets": [{"set": k, **elig[k]} for k in order[::-1][:TOP_SETS]],
        "per_pair": per_pair,
        "biggest_cells": per_cell,
        "calibration": calib,
        "platt": platt,
        "delta_std": float(delta.std()),
    }
