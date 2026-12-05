"""T7 D1, sibling-checkpoint agreement (H-swap-resolution): three scorers
trained on the same data rank the same random single-card swaps per deck.
High agreement on whole decks but low agreement on swaps means a greedy
builder's single-swap decisions are model noise."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from _lib.markdown import banner, print_table
from _lib.markdown import num as fmt
from _lib.stats import spearman
from scorer_probes import probe_lib as pl
from scorer_probes.t7_artifacts_parts.common import SEED, AlignedPair, Scoring


@dataclass(frozen=True)
class SwapSet:
    """Where one deck's base list and its swapped lists sit in the scored lists."""

    base: int
    swaps: list[int]


def swap_lists(pairs: list[AlignedPair], n_swaps: int) -> tuple[list[list[str]], list[SwapSet]]:
    """Each deck as built, then ``n_swaps`` random swaps of a nonland card for an unused one
    (seeded per deck line)."""
    lists: list[list[str]] = []
    per_deck: list[SwapSet] = []
    for rec in pairs:
        rng = np.random.default_rng([SEED, 3, rec.line])
        base_i = len(lists)
        lists.append(rec.deck)
        idxs = []
        for _ in range(n_swaps):
            out_k = int(rng.integers(len(rec.nonlands)))
            in_k = int(rng.integers(len(rec.unused)))
            nonlands = list(rec.nonlands)
            nonlands[out_k] = rec.unused[in_k]
            idxs.append(len(lists))
            lists.append(rec.lands + nonlands)
        per_deck.append(SwapSet(base_i, idxs))
    return lists, per_deck


def _nan_if_empty(value, ok: np.ndarray) -> float:
    return float(value(ok)) if len(ok) else float("nan")


def pair_agreement(a: str, b: str, base_scores: dict[str, np.ndarray],
                   deltas: dict[str, np.ndarray]) -> dict:
    """How far two models agree on whole decks and on each deck's swaps."""
    da, db = deltas[a], deltas[b]
    rhos = np.array([spearman(da[k], db[k]) for k in range(len(da))], dtype=float)
    ok = rhos[~np.isnan(rhos)]
    return {"pair": f"{a} vs {b}",
            "deck_spearman": spearman(base_scores[a], base_scores[b]),
            "swap_spearman_mean": _nan_if_empty(np.mean, ok),
            "swap_spearman_median": _nan_if_empty(np.median, ok),
            "swap_spearman_share_negative": _nan_if_empty(lambda x: (x < 0).mean(), ok),
            "n_decks_with_rho": int(len(ok)),
            "delta_sign_agreement": float(np.mean(np.sign(da) == np.sign(db))),
            "top1_swap_agreement": float(np.mean([np.argmax(da[k]) == np.argmax(db[k])
                                                  for k in range(len(da))]))}


def _print_scale(names: list[str], base_scores: dict, deltas: dict) -> None:
    print("\n### Per-model swap-delta scale\n")
    print_table(["model", "base score mean", "base sd", "mean |dScore| per swap",
                 "share of swaps improving"],
                [[n, f"{base_scores[n].mean():+.3f}", f"{base_scores[n].std():.3f}",
                  f"{np.abs(deltas[n]).mean():.4f}", f"{100 * (deltas[n] > 0).mean():.1f}%"]
                 for n in names])


def _print_agreement(out_pairs: list[dict], n_swaps: int) -> None:
    print("\n### Between-model agreement\n")
    print_table(["model pair", "deck-level spearman (base scores)",
                 "mean per-deck swap spearman", "median", "share rho<0",
                 "delta sign agreement", "top-1 swap agreement"],
                [[r["pair"], fmt(r["deck_spearman"], 3), fmt(r["swap_spearman_mean"], 3),
                  fmt(r["swap_spearman_median"], 3),
                  f"{100 * r['swap_spearman_share_negative']:.0f}%",
                  fmt(r["delta_sign_agreement"], 3), fmt(r["top1_swap_agreement"], 3)]
                 for r in out_pairs])
    print(f"\nchance level for top-1 swap agreement = "
          f"{1.0 / max(n_swaps, 1):.3f}; for sign agreement ~0.5 when the "
          "improve-rate is balanced.")
    print("Deck-level agreement >> swap-level agreement means the checkpoints "
          "rank whole decks\nthe same way but disagree about which single card "
          "swap is best -- so deck search's\nindividual picks are riding "
          "on checkpoint noise.")


def probe_d_swaps(probes: dict[str, pl.Probe], scoring: Scoring, pairs: list[AlignedPair],
                  n_swaps: int) -> dict:
    banner("D1 -- SIBLING-CHECKPOINT AGREEMENT (H-swap-resolution)")
    if not pairs:
        print("no usable decks")
        return {}

    lists, per_deck = swap_lists(pairs, n_swaps)
    scores: dict[str, np.ndarray] = {}
    for name, p in probes.items():
        print(f"scoring {len(lists)} decks with {name} ...")
        scores[name] = scoring.score_lists(lists, p)

    names = list(probes)
    base_scores = {n: _base_scores(s, per_deck) for n, s in scores.items()}
    deltas = {n: _swap_deltas(s, per_deck) for n, s in scores.items()}
    _print_scale(names, base_scores, deltas)
    out_pairs = [pair_agreement(a, b, base_scores, deltas) for a, b in combinations(names, 2)]
    _print_agreement(out_pairs, n_swaps)

    return {
        "n_decks": len(per_deck), "n_swaps_per_deck": n_swaps,
        "models": {n: str(probes[n].checkpoint) for n in names},
        "per_model": {n: _model_summary(base_scores[n], deltas[n]) for n in names},
        "pairs": out_pairs,
    }


def _base_scores(s: np.ndarray, per_deck: list[SwapSet]) -> np.ndarray:
    return np.array([s[d.base] for d in per_deck])


def _swap_deltas(s: np.ndarray, per_deck: list[SwapSet]) -> np.ndarray:
    """Per deck, each swap's score minus the deck's base score."""
    return np.array([[s[i] - s[d.base] for i in d.swaps] for d in per_deck])


def _model_summary(base: np.ndarray, deltas: np.ndarray) -> dict:
    return {"base_mean": float(base.mean()), "base_sd": float(base.std()),
            "mean_abs_delta": float(np.abs(deltas).mean()),
            "share_improving": float((deltas > 0).mean())}
