"""What several T7 probes read: the seed, the scoring kit, quantile bins, the
winnability label lookup and the aligned gen4-256 (pool, deck) pairs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from _lib.stats import ols
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import DeckBank

from sealed.domain import card_embedding_layout as layout
from sealed.infrastructure.pool_file_reader import parse_generated_decks, parse_pools

SEED = 42
MIN_NONLANDS = 4          # a pair needs this many nonland cards in its deck


def resid(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """OLS residual of y on [1, controls...]."""
    A = np.column_stack([np.ones(len(y)), controls])
    return y - A @ ols(A, y).beta


@dataclass(frozen=True)
class Scoring:
    """The production scorer, the deck bank it caches embeddings in, and the
    scoring chunk size."""

    probe: pl.Probe
    bank: DeckBank
    chunk: int

    def score_lists(self, lists: list[list[str]], probe: pl.Probe | None = None) -> np.ndarray:
        """Score decks given as name lists (with ``probe``, default the
        production scorer), building matrices chunk by chunk."""
        emb = self.bank.emb
        return (probe or self.probe).score_streaming(
            len(lists), lambda i: np.stack([emb[n] for n in lists[i]]), self.chunk)


@dataclass(frozen=True)
class QuantileBin:
    """One non-empty bin of ``quantile_bins``: its 0-based index, edges and members."""

    index: int
    lo: float
    hi: float
    sel: np.ndarray


def quantile_bins(x: np.ndarray, cap: int, per_bin: int) -> list[QuantileBin]:
    """``x`` cut at its quantiles into ``min(cap, max(2, len(x) // per_bin))``
    bins, tied edges merged, empty bins left out."""
    n_bins = min(cap, max(2, len(x) // per_bin))
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    bins = (QuantileBin(k, float(edges[k]), float(edges[k + 1]), idx == k)
            for k in range(len(edges) - 1))
    return [b for b in bins if b.sel.any()]


@dataclass(frozen=True)
class LabelOf:
    """A card's ``shrunk_play_score`` label, ``fallback`` where it has none."""

    winnability_labels: dict
    fallback: float

    def __call__(self, name: str) -> float:
        r = self.winnability_labels.get(name)
        v = r.get("shrunk_play_score") if r else None
        return self.fallback if v is None else float(v)


@dataclass(frozen=True)
class AlignedPair:
    """A line-aligned (pool, deck) pair: the deck split into its nonbasic lands
    (never touched) and nonland cards, the unused pool nonland cards that are legal
    additions, and the labels used to pick the best and worst card."""

    line: int
    set_code: str
    lands: list[str]
    nonlands: list[str]
    unused: list[str]
    avg_nonland_mv: float
    nonland_labels: list[float]
    unused_labels: list[float]

    @property
    def deck(self) -> list[str]:
        return self.lands + self.nonlands


class PairSampler:
    """Samples usable aligned pairs from a gen4-256 corpus, counting the skips."""

    def __init__(self, bank: DeckBank, label_of: Callable[[str], float]):
        self.bank = bank
        self.label_of = label_of
        self.stats: Counter = Counter()

    def sample(self, corpus: pl.ContextCorpus, n_decks: int) -> tuple[list[AlignedPair], Counter]:
        """Up to ``n_decks`` usable pairs in a seeded random line order, and the
        line counts and skip reasons."""
        pools, decks = parse_pools(corpus.pools), parse_generated_decks(corpus.decks)
        n = min(len(pools), len(decks))
        self.stats = Counter(pool_lines=len(pools), deck_lines=len(decks))
        order = np.random.default_rng(SEED).permutation(n)
        out: list[AlignedPair] = []
        for idx in order:
            if len(out) >= n_decks:
                break
            pair = self._pair(int(idx), pools[idx], decks[idx])
            if pair is not None:
                out.append(pair)
        self.stats["pairs_used"] = len(out)
        return out, self.stats

    def _skip(self, reason: str) -> None:
        self.stats[reason] += 1

    def _is_land(self, card: str) -> bool:
        return layout.is_land_embedding(self.bank.emb[card])

    def _pair(self, line: int, pool_rec, deck_rec) -> AlignedPair | None:
        if pool_rec.set_code != deck_rec.set_code:
            return self._skip("set_mismatch")
        nonbasic = pl.nonbasic(deck_rec.cards)
        pool_cnt, deck_cnt = Counter(pool_rec.cards), Counter(nonbasic)
        reason = self._deck_problem(nonbasic, pool_cnt, deck_cnt)
        if reason:
            return self._skip(reason)
        lands, nonlands = self._split(nonbasic)
        if len(nonlands) < MIN_NONLANDS:
            return self._skip("too_few_nonlands")
        unused = self._unused(pool_cnt, deck_cnt)
        if not unused:
            return self._skip("no_unused_nonland")
        return AlignedPair(line, pool_rec.set_code, lands, nonlands, unused,
                           self._avg_mv(nonlands), self._labels(nonlands), self._labels(unused))

    def _split(self, nonbasic: list[str]) -> tuple[list[str], list[str]]:
        """The deck's nonbasic lands and its nonland cards."""
        lands = [c for c in nonbasic if self._is_land(c)]
        return lands, [c for c in nonbasic if not self._is_land(c)]

    def _avg_mv(self, nonlands: list[str]) -> float:
        return float(np.mean([float(self.bank.emb[c][-pl.FC + layout.MANA_VALUE])
                              for c in nonlands]))

    def _labels(self, cards: list[str]) -> list[float]:
        return [self.label_of(c) for c in cards]

    def _deck_problem(self, nonbasic: list[str], pool_cnt: Counter,
                      deck_cnt: Counter) -> str | None:
        if any(deck_cnt[k] > pool_cnt.get(k, 0) for k in deck_cnt):
            return "deck_not_in_pool"
        if not all(self.bank.card_ok(c) for c in nonbasic):
            return "deck_card_no_embedding"
        return None

    def _unused(self, pool_cnt: Counter, deck_cnt: Counter) -> list[str]:
        """The pool's nonland cards beyond the deck's copies, one entry per copy."""
        unused: list[str] = []
        for card, k in pool_cnt.items():
            extra = k - deck_cnt.get(card, 0)
            if extra <= 0 or pl.is_basic(card):
                continue
            if not self.bank.card_ok(card):
                self._skip("pool_card_no_embedding")
            elif not self._is_land(card):     # only nonland cards may move
                unused.extend([card] * extra)
        return unused
