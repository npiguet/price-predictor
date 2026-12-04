"""Section ``addrobust`` (scores decks with the scorer): the add-a-card
deltas on forge-best decks, which no scorer built.

Each context is one forge-best deck; its add candidates are the best-labelled
nonland cards of the next five same-set builds that the deck lacks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from _lib import corpora
from scorer_probes import probe_lib as pl
from scorer_probes.card_store import nonbasic

from sealed.domain import card_embedding_layout as layout

DECKS_PER_SET = 6      # the context's own deck plus the five builds its adds come from
MAX_SETS = 50          # sets scanned for contexts
MAX_CONTEXTS = 40
MAX_ADDS = 10          # best-labelled candidates kept per context
MIN_ADDS = 5
HIGH_Q = 0.05


@dataclass(frozen=True)
class AddContext:
    """A deck's matrix and its add candidates, ``(label, name)`` best first."""

    base: np.ndarray
    adds: list[tuple[float, str]]

    def matrices(self, probe: pl.Probe) -> list[np.ndarray]:
        """The deck, then the deck plus each add."""
        return [self.base, *(np.vstack([self.base, probe.embedding(c)[None, :]])
                             for _, c in self.adds)]


@dataclass(frozen=True)
class AddSource:
    probe: pl.Probe
    winnability_labels: dict

    def label(self, name: str) -> float | None:
        """The card's shrunk_play_score when it is an embeddable nonland."""
        e = self.probe.embedding(name)
        if e is None or layout.is_land_embedding(e):
            return None
        return (self.winnability_labels.get(name) or {}).get("shrunk_play_score")

    def candidates(self, deck: list[str], others: list[tuple[str, ...]]) -> list:
        found = [(q, c) for other in others for c in nonbasic(other)
                 if c not in deck and (q := self.label(c)) is not None]
        return sorted(set(found), reverse=True)[:MAX_ADDS]

    def context(self, decks: list[tuple[str, ...]]) -> AddContext | None:
        deck = nonbasic(decks[0])
        bm = self.probe.deck_matrix_or_none(deck)
        if bm is None:
            return None
        adds = self.candidates(deck, decks[1:DECKS_PER_SET])
        return AddContext(bm, adds) if len(adds) >= MIN_ADDS else None


def forge_best_by_set(match_file) -> dict[str, list[tuple[str, ...]]]:
    """Up to ``DECKS_PER_SET`` forge-best decks of each set, in file order."""
    by_set: dict[str, list[tuple[str, ...]]] = {}
    quota = pl.DeckQuota(DECKS_PER_SET,
                         group=lambda d: d.set_code if d.method == "forge-best" else None)
    for d in pl.sample_match_decks(pl.match_decks([match_file]), quota):
        by_set.setdefault(d.set_code, []).append(d.cards)
    return by_set


def contexts(source: AddSource, by_set: dict[str, list[tuple[str, ...]]]) -> list[AddContext]:
    found = []
    for s in [s for s, v in by_set.items() if len(v) >= DECKS_PER_SET][:MAX_SETS]:
        ctx = source.context(by_set[s])
        if ctx is not None:
            found.append(ctx)
        if len(found) >= MAX_CONTEXTS:
            break
    return found


def add_deltas(probe: pl.Probe, ctxs: list[AddContext]) -> tuple[np.ndarray, np.ndarray]:
    """Each add's score delta over its deck, and its label."""
    scores = probe.score_matrices([m for ctx in ctxs for m in ctx.matrices(probe)])
    d, qv = [], []
    idx = 0
    for ctx in ctxs:
        d.extend(scores[idx + 1 + j] - scores[idx] for j in range(len(ctx.adds)))
        qv.extend(q for q, _ in ctx.adds)
        idx += 1 + len(ctx.adds)
    return np.array(d), np.array(qv)


def run(args: argparse.Namespace) -> None:
    probe = pl.Probe.from_args(args)
    source = AddSource(probe, corpora.load_winnability_labels(args.winnability_labels))
    ctxs = contexts(source, forge_best_by_set(args.gen0_match_file))
    d, qv = add_deltas(probe, ctxs)
    print(f"forge-best contexts: {len(ctxs)}, adds: {len(d)}")
    print(f"delta_add mean={d.mean():+.3f} sd={d.std():.3f}"
          f" frac>0={100 * (d > 0).mean():.1f}%")
    hi = qv >= HIGH_Q
    print(f"top-quality adds (q>={HIGH_Q}): mean={d[hi].mean():+.3f}"
          f" n={hi.sum()} frac>0={100 * (d[hi] > 0).mean():.1f}%")
