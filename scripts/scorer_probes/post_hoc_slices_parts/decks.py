"""Section ``decks``: nonbasic lands per deck in each builder file, and the
gen4-512 builds' colour-count distribution, per-set extremes and
snow-basics/Wastes count."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scorer_probes.card_store import CardStore, is_basic, nonbasic

from sealed.domain.deck import GeneratedDeck
from sealed.infrastructure.corpus_files import read_generated_decks

LAND_SAMPLE = 3000     # decks per builder file the nonbasic-land counts read
COLOUR_SAMPLE = 5000   # gen4-512 decks the colour-count census reads
MIN_SET_DECKS = 15     # a set's census decks, for its mean colour count
N_EXTREME_SETS = 5


def deck_colours(store: CardStore, cards: tuple[str, ...]) -> int:
    """How many colours the deck's nonbasic cards carry pips of (cards with no
    embedding count none)."""
    present = np.zeros(5, dtype=bool)
    for name in nonbasic(cards):
        pips = store.pips(name)
        if pips is not None:
            present |= pips > 0
    return int(present.sum())


def print_nonbasic_lands(store: CardStore, path: Path) -> None:
    counts = Counter(sum(1 for c in deck.cards if not is_basic(c) and store.is_land(c))
                     for deck in read_generated_decks(path, limit=LAND_SAMPLE))
    tot = sum(counts.values())
    dist = " ".join(f"{k}:{100 * v / tot:.0f}%" for k, v in sorted(counts.items()))
    print(f"{path.name}: nonbasic lands/deck -> {dist}")


@dataclass
class ColourCensus:
    """The gen4-512 builds: snow-basic and Wastes decks over every deck, colour
    counts over the first ``COLOUR_SAMPLE``."""

    store: CardStore
    decks: int = 0
    snow: int = 0
    wastes: int = 0
    counts: Counter = field(default_factory=Counter)
    per_set: defaultdict = field(default_factory=lambda: defaultdict(list))

    def add(self, deck: GeneratedDeck) -> None:
        cards = deck.cards
        self.decks += 1
        self.snow += any("snow-covered" in c.lower() for c in cards)
        self.wastes += any(c.lower() == "wastes" for c in cards)
        if self.decks <= COLOUR_SAMPLE:
            n = deck_colours(self.store, cards)
            self.counts[n] += 1
            self.per_set[deck.set_code].append(n)

    def report(self) -> None:
        print(f"gen4-512: {self.decks} decks, snow-basic decks {self.snow}, "
              f"wastes decks {self.wastes}")
        n5 = sum(self.counts.values())
        print(f"color-count distribution (first {COLOUR_SAMPLE}):",
              {k: f"{100 * v / n5:.0f}%" for k, v in sorted(self.counts.items())})
        rows = [(s, np.mean(v)) for s, v in self.per_set.items() if len(v) >= MIN_SET_DECKS]
        rows.sort(key=lambda r: r[1])
        print("mean colors by set: lowest",
              [(s, round(m, 2)) for s, m in rows[:N_EXTREME_SETS]],
              "highest", [(s, round(m, 2)) for s, m in rows[-N_EXTREME_SETS:]])


def run(args: argparse.Namespace) -> None:
    store = CardStore(args.cards_path)
    for path in [args.decks_gen4_512, args.decks_gen4_256, args.decks_gen5]:
        print_nonbasic_lands(store, path)
    census = ColourCensus(store)
    for deck in read_generated_decks(args.decks_gen4_512):
        census.add(deck)
    census.report()
