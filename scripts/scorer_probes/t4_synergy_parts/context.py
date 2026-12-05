"""T4's context decks: the same-set match decks every probe swaps cards into,
the per-set candidate pools drawn from them, and the summaries the probes
report."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from _lib.stats import Summary
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import CardBook, CardInfo, DeckBank

from price_predictor.domain.value_objects import WUBRG

PREFERRED_METHODS = ("forge-best", "forge-3sub", "gen4-512", "gen4-256")
MIN_NONLANDS = 8  # a context deck holds at least this many nonland cards


def summarize(xs) -> dict:
    """mean / SE / n / t / two-sided p of a one-sample (paired) mean."""
    return Summary.of(xs).as_dict()


def summary_cell(s: dict) -> str:
    """A ``summarize`` result as one table cell."""
    return (f"{s['mean']:+.4f} +/- {s['se']:.4f}  (n={s['n']:>3}, "
            f"t={s['t']:+.2f}, p={s['p']:.3g})")


def mean_pm(s: dict) -> str:
    return f"{s['mean']:+.4f} +/- {s['se']:.4f}"


def swap_candidate(info: CardInfo | None) -> bool:
    """Whether a pool card may be swapped in: resolvable, a nonland, and
    neither hybrid nor Phyrexian (both blur its pips)."""
    return info is not None and not info.is_land and not info.hybrid


@dataclass(frozen=True)
class ContextDeck:
    """A distinct match deck of a wanted set: its nonbasic cards, its pip
    colours, and its nonland slots worst label first (the fillers a swap
    replaces)."""

    did: int
    set_code: str
    method: str
    names: tuple[str, ...]
    nameset: frozenset[str]
    infos: list[CardInfo]
    colors: frozenset[str]
    nonland_idx: list[int]
    fillers: list[int]

    @property
    def preferred(self) -> bool:
        return self.method in PREFERRED_METHODS

    @property
    def n_removal(self) -> int:
        return sum(1 for i in self.nonland_idx if self.infos[i].is_removal)

    def on_colour(self, colors: frozenset[str]) -> bool:
        return colors <= self.colors

    @classmethod
    def of(cls, book: CardBook, deck: pl.MatchDeck, did: int) -> ContextDeck | None:
        """None when a card does not resolve or the deck has too few nonland cards."""
        nonbasic = pl.nonbasic(deck.cards)
        infos = [book.get(c) for c in nonbasic]
        if any(i is None for i in infos):
            return None
        nonland_idx = [i for i, inf in enumerate(infos) if not inf.is_land]
        if len(nonland_idx) < MIN_NONLANDS:
            return None
        pips = np.zeros(5)
        for i in nonland_idx:
            pips += infos[i].pips
        # filler slots: the deck's nonland cards ranked by shrunk_play_score
        # (corpus-median fallback for unlabeled cards); bottom-k are the fillers.
        fillers = sorted(nonland_idx, key=lambda i: (infos[i].qv, nonbasic[i], i))
        colors = frozenset(c for c, p in zip(WUBRG, pips) if p > 0)
        return cls(did=did, set_code=deck.set_code, method=deck.method, names=tuple(nonbasic),
                   nameset=frozenset(nonbasic), infos=infos, colors=colors,
                   nonland_idx=nonland_idx, fillers=fillers)


@dataclass(frozen=True)
class DeckCaps:
    """Context decks kept per set: from preferred methods, and from the others."""

    preferred: int
    other: int

    def cap(self, group: tuple[str, bool]) -> int:
        return self.preferred if group[1] else self.other


class DeckCollector:
    """Turns sampled match decks into ``ContextDeck``s, numbering the kept ones
    and counting the unresolvable."""

    def __init__(self, book: CardBook, sets_needed: set[str]):
        self.book, self.sets_needed = book, sets_needed
        self.kept = self.unresolvable = 0

    def group(self, d: pl.MatchDeck) -> tuple[str, bool] | None:
        if d.set_code not in self.sets_needed:
            return None
        return d.set_code, d.method in PREFERRED_METHODS

    def make(self, d: pl.MatchDeck) -> ContextDeck | None:
        rec = ContextDeck.of(self.book, d, self.kept)
        self.unresolvable += rec is None
        self.kept += rec is not None
        return rec


def collect_context_decks(book: CardBook, match_files: list[Path], sets_needed: set[str],
                          caps: DeckCaps) -> dict[str, list[ContextDeck]]:
    """Distinct decks of the wanted sets, capped per (set, preferred?)."""
    out: dict[str, list[ContextDeck]] = defaultdict(list)
    collector = DeckCollector(book, sets_needed)
    quota = pl.DeckQuota(caps.cap, group=collector.group)
    for rec in pl.sample_match_decks(pl.match_decks(match_files), quota, make=collector.make):
        out[rec.set_code].append(rec)
    for s in out:
        out[s].sort(key=lambda d: (not d.preferred, d.did))
    print(f"  context decks: {collector.kept} kept, {collector.unresolvable} "
          f"unresolvable, over {len(out)} sets", flush=True)
    return out


def build_set_pools(decks_by_set: dict[str, list[ContextDeck]]) -> dict[str, Counter]:
    """Per-set candidate pool: card name -> how many collected decks use it."""
    return {s: Counter(n for d in decks for n in set(d.names))
            for s, decks in decks_by_set.items()}


@dataclass(frozen=True)
class Setup:
    """What every probe reads: the card book, the bank its decks go to, the
    context decks by set and the per-set pools."""

    book: CardBook
    bank: DeckBank
    decks_by_set: dict[str, list[ContextDeck]]
    pools: dict[str, Counter]

    @property
    def all_decks(self) -> list[ContextDeck]:
        return [d for s in sorted(self.decks_by_set) for d in self.decks_by_set[s]]

    def pool_cards(self, set_code: str, ctx: ContextDeck) -> list[tuple[str, int]]:
        """The set's pool cards ``ctx`` may take in: on its colours, not in it,
        swappable; with how many decks use each, in pool order."""
        out = []
        for name, freq in self.pools[set_code].items():
            info = self.book.get(name) if name not in ctx.nameset else None
            if swap_candidate(info) and ctx.on_colour(info.colors):
                out.append((name, freq))
        return out
