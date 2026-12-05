"""T0: observational score landscape.

Samples decks of every builder method from the match corpora, scores them with
the production scorer, computes per-deck macro features, and writes a CSV for
downstream statistical cuts.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _domain.card import Card
from _domain.card_features import card_features
from _lib import corpora
from _lib.csvio import write_csv
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl

from sealed.domain import card_embedding_layout as layout

OUT_NAME = "t0_decks.csv"
PER_METHOD_CAP = 4000
# (column, card_features key): the decks' card counts, in column order; the
# card-draw count (noncreature cards that draw) sits between vanilla and instant.
COUNTS_BEFORE_DRAW = (("n_creatures", "is_creature"), ("n_removal", "is_removal"),
                      ("n_evasion", "has_evasion"), ("n_flying", "has_flying"),
                      ("n_vanilla", "vanilla"))
COUNTS_AFTER_DRAW = (("n_instant", "is_instant"), ("n_sorcery", "is_sorcery"),
                     ("n_aura", "is_aura"), ("n_equipment", "is_equipment"))
# (column, winnability label) averaged over a deck's labelled nonbasic cards
LABEL_MEANS = (("mean_play_score", "shrunk_play_score"), ("mean_cast_lift", "shrunk_cast_lift"),
               ("mean_played_rate", "shrunk_played_rate"))


def collect_decks(match_files: list[Path]) -> list[pl.MatchDeck]:
    decks = list(pl.sample_match_decks(pl.match_decks(match_files),
                                       pl.DeckQuota(PER_METHOD_CAP)))
    print("collected:", dict(Counter(d.method for d in decks)))
    return decks


class CardFacts:
    """Each card's embedding and ``card_features``, the features memoized by name."""

    def __init__(self, probe: pl.Probe):
        self.probe = probe
        self._features: dict[str, dict | None] = {}

    def features(self, name: str) -> dict | None:
        if name not in self._features:
            text = self.probe.locator.load_text(name)
            self._features[name] = card_features(Card(text)) if text else None
        return self._features[name]

    def of(self, names: list[str]) -> tuple[np.ndarray, list[dict]] | None:
        """The stacked embeddings and the features of ``names``; None when a
        card has no embedding or no text."""
        mats, feats = [], []
        for name in names:
            emb = self.probe.embedding(name)
            if emb is None:
                return None
            mats.append(emb)
            feats.append(self.features(name))
        if any(f is None for f in feats):
            return None
        return np.stack(mats), feats


def mana_shape(det: np.ndarray) -> dict | None:
    """Nonland card count, colours, curve and pip shares of a deck's stacked
    deterministic blocks; None for a deck without a nonland card."""
    is_land = det[:, layout.IS_LAND] > 0.5
    n_nonlands = int((~is_land).sum())
    if n_nonlands == 0:
        return None
    pip_sum = det[:, layout.COLOR_PIPS].sum(axis=0)
    nonland_mv = det[:, layout.MANA_VALUE][~is_land]
    sorted_pips = np.sort(pip_sum)[::-1]
    total_pips = float(pip_sum.sum())
    return {
        "n_nonlands": n_nonlands,
        "n_nonbasic_lands": int(is_land.sum()),
        "n_colors": int((pip_sum > 0).sum()),
        "avg_mv": float(nonland_mv.mean()),
        "mv_le2": int((nonland_mv <= 2).sum()),
        "mv_3_4": int(((nonland_mv >= 3) & (nonland_mv <= 4)).sum()),
        "mv_ge5": int((nonland_mv >= 5).sum()),
        "mv_ge6": int((nonland_mv >= 6).sum()),
        "primary_pip_share": float(sorted_pips[0] / total_pips) if total_pips else 0.0,
        "splash_pips": float(sorted_pips[2:].sum()),
    }


def count(feats: list[dict], key: str) -> int:
    return sum(bool(f[key]) for f in feats)


def counts(feats: list[dict], columns: tuple[tuple[str, str], ...]) -> dict:
    return {col: count(feats, key) for col, key in columns}


def draws_cards(f: dict) -> bool:
    """A noncreature card that draws."""
    return bool(f["draws_cards"] and not f["is_creature"])


def stat_sum(feats: list[dict], key: str) -> float:
    """Power or toughness summed, a card without one counting 0."""
    return float(np.nansum([f[key] or 0 for f in feats]))


def card_counts(feats: list[dict]) -> dict:
    """The deck's card counts by class and its summed power and toughness."""
    return {
        **counts(feats, COUNTS_BEFORE_DRAW),
        "n_carddraw": sum(draws_cards(f) for f in feats),
        **counts(feats, COUNTS_AFTER_DRAW),
        "sum_power": stat_sum(feats, "power"),
        "sum_tough": stat_sum(feats, "toughness"),
    }


def deck_features(facts: CardFacts, deck: list[str]) -> dict | None:
    """The deck's macro features; None when a nonbasic card is missing or the
    deck holds no nonland card."""
    nonbasic = pl.nonbasic(deck)
    cards = facts.of(nonbasic)
    if cards is None:
        return None
    mats, feats = cards
    shape = mana_shape(mats[:, -layout.FEATURE_COUNT:])
    if shape is None:
        return None
    return {"n_cards": len(nonbasic), **shape, **card_counts(feats),
            "n_dupes": len(nonbasic) - len(set(nonbasic))}


def mean_label(labels: list[dict | None], key: str) -> float:
    """The mean of one label over the labelled cards, NaN when none is."""
    vals = [r[key] for r in labels if r and r[key] is not None]
    return float(np.mean(vals)) if vals else np.nan


def label_means(wr: dict, deck: list[str]) -> dict:
    labels = [wr.get(c) for c in pl.nonbasic(deck)]
    return {col: mean_label(labels, key) for col, key in LABEL_MEANS}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_match_files_argument(ap)
    add_out_dir_argument(ap)
    return ap.parse_args()


def main():
    args = parse_args()
    return run_probe(args, lambda: run(args), __file__)


def featurize(probe: pl.Probe, decks: list[pl.MatchDeck], wr: dict):
    """``(rows, matrices)``: one feature row and one embedding matrix per deck
    whose cards all resolve."""
    facts = CardFacts(probe)
    rows, mats = [], []
    for d in decks:
        feat = deck_features(facts, d.cards)
        if feat is not None:
            rows.append({**feat, "method": d.method, "set_code": d.set_code,
                         **label_means(wr, d.cards)})
            mats.append(probe.deck_matrix(d.cards))
    print(f"featurized {len(rows)} decks ({len(decks) - len(rows)} skipped); scoring...")
    return rows, mats


def run(args: argparse.Namespace) -> None:
    probe = pl.Probe.from_args(args)
    wr = corpora.load_winnability_labels(args.winnability_labels)
    rows, mats = featurize(probe, collect_decks(args.match_files), wr)
    scores = probe.score_matrices(mats)
    rows = [{**r, "score": float(s)} for r, s in zip(rows, scores)]

    out = args.out_dir / OUT_NAME
    write_csv(out, rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    sys.exit(main())
