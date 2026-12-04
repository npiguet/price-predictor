"""Section ``colors``: splash economics in the gen4-512 builds: main-color
against off-color card labels by deck color count, the exact color-count
census, and the 5-color decks' set concentration and multicolor share.
Writes ``post_hoc_colors.json`` (``make_figures``' color-economics figure)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from _lib import corpora
from _lib.jsonio import write_json
from scorer_probes.card_store import CardStore, nonbasic

from sealed.infrastructure.pool_file_reader import parse_generated_decks

OUT_NAME = "post_hoc_colors.json"
TOP_4C_SETS = 8


@dataclass(frozen=True)
class DeckPips:
    """A deck's nonbasic cards' pip vectors and their sum over every copy."""

    per_card: dict[str, np.ndarray]
    total: np.ndarray

    @classmethod
    def of(cls, store: CardStore, cards: list[str]) -> DeckPips | None:
        """None when a card has no embedding."""
        total = np.zeros(5)
        per_card = {}
        for c in cards:
            p = store.pips(c)
            if p is None:
                return None
            per_card[c] = p
            total += p
        return cls(per_card, total)

    @property
    def n_colors(self) -> int:
        return int((self.total > 0).sum())


def splash_group() -> dict:
    return {"main": [], "splash": [], "n_splash": []}


@dataclass
class SplashTally:
    """Per deck color count (4 = four or more), the labels of the main-color
    and off-color cards and each deck's off-color card count; the census."""

    winnability_labels: dict
    census: Counter = field(default_factory=Counter)
    sets5: Counter = field(default_factory=Counter)
    sets4: Counter = field(default_factory=Counter)
    gold5: list = field(default_factory=list)
    groups: defaultdict = field(default_factory=lambda: defaultdict(splash_group))

    def add(self, set_code: str, pips: DeckPips) -> None:
        n = pips.n_colors
        self.census[n] += 1
        if n == 5:
            self.sets5[set_code] += 1
            self.gold5.append(np.mean([(p > 0).sum() >= 2 for p in pips.per_card.values()]))
        elif n == 4:
            self.sets4[set_code] += 1
        if n >= 2:
            self.add_splash(min(n, 4), pips)

    def add_splash(self, key: int, pips: DeckPips) -> None:
        primary = set(np.argsort(pips.total)[::-1][:2])
        group = self.groups[key]
        n_splash = 0
        for c, p in pips.per_card.items():
            cols = set(np.nonzero(p > 0)[0])
            q = (self.winnability_labels.get(c) or {}).get("shrunk_play_score")
            if not cols or q is None:
                continue
            on_main = cols <= primary
            group["main" if on_main else "splash"].append(q)
            n_splash += not on_main
        group["n_splash"].append(n_splash)

    def rows(self) -> dict:
        """One table row per color-count tier, printed as it is built."""
        rows = {}
        print(f"{'deck colors':12s} {'decks':>6s} {'main mean q':>12s} "
              f"{'off-color mean q':>17s} {'off-color cards/deck':>21s}")
        for k in sorted(self.groups):
            s = self.groups[k]
            sp = np.mean(s["splash"]) if s["splash"] else float("nan")
            lbl = f"{k}" + ("+" if k == 4 else "")
            rows[lbl] = {"decks": len(s["n_splash"]),
                         "main_q": float(np.mean(s["main"])),
                         "splash_q": (None if not s["splash"] else float(sp)),
                         "splash_cards": float(np.mean(s["n_splash"]))}
            print(f"{lbl:12s} {len(s['n_splash']):6d} {np.mean(s['main']):12.4f} "
                  f"{sp:17.4f} {np.mean(s['n_splash']):21.1f}")
        return rows

    def report(self) -> dict:
        print("color-count census:", dict(sorted(self.census.items())))
        rows = self.rows()
        print("5-color decks by set:", dict(self.sets5.most_common()))
        if self.gold5:
            print(f"mean multicolor-card share in 5-color decks: "
                  f"{100 * np.mean(self.gold5):.0f}%")
        print("4-color decks, top sets:", dict(self.sets4.most_common(TOP_4C_SETS)))
        return {"census": dict(sorted(self.census.items())), "by_colors": rows,
                "sets5": dict(self.sets5.most_common()),
                "gold_share_5c": (float(np.mean(self.gold5)) if self.gold5 else None),
                "sets4_top": dict(self.sets4.most_common(TOP_4C_SETS))}


def run(args: argparse.Namespace) -> None:
    store = CardStore(args.cards_path)
    tally = SplashTally(corpora.load_winnability_labels(args.winnability_labels))
    for deck in parse_generated_decks(args.decks_gen4_512):
        pips = DeckPips.of(store, nonbasic(deck.cards))
        if pips is not None:
            tally.add(deck.set_code, pips)
    out = args.out_dir / OUT_NAME
    write_json(out, tally.report(), indent=1)
    print("saved", out)
