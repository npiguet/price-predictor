"""T4 P-B, duplicates ladder: k copies of one card A in a deck's k worst
slots against k distinct cards whose single-swap marginal there matched A's."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scorer_probes.probe_lib import DeckBank, swapped
from scorer_probes.t4_synergy_parts.context import ContextDeck, Setup, summarize, swap_candidate

LABEL_BAND = (0.03, 0.10)  # the label range a P-B card A is drawn from
CARDS_PER_SET = 2          # P-B cards per set: its most-played in the band
COPIES = (1, 2, 3)         # the ladder's rungs: k copies of A
MIN_CANDS = 4              # distinct candidates a unit needs (MAX(COPIES) + 1)


def in_band(q: float | None) -> bool:
    lo, hi = LABEL_BAND
    return q is not None and lo <= q <= hi


def b_card(info) -> bool:
    """A swappable creature labelled inside ``LABEL_BAND``."""
    return swap_candidate(info) and info.is_creature and in_band(info.q)


def most_played(setup: Setup, set_code: str) -> list[str]:
    """The set's ``CARDS_PER_SET`` most-played P-B cards (ties by name)."""
    cands = sorted((-freq, name) for name, freq in setup.pools[set_code].items()
                   if b_card(setup.book.get(name)))
    return [n for _, n in cands[:CARDS_PER_SET]]


def pick_b_cards(setup: Setup, n_cards: int) -> list[dict]:
    """Per set: the 2 most-played creatures with label q in [0.03, 0.10],
    every set's first before any set's second."""
    per_set = {s: most_played(setup, s) for s in sorted(setup.pools)}
    return [{"card": per_set[s][rank], "set": s}
            for rank in range(CARDS_PER_SET) for s in per_set
            if rank < len(per_set[s])][:n_cards]


@dataclass(frozen=True)
class BUnit:
    """Card A in one context: the single swaps of A and of each candidate into
    the worst filler slot (bank indices)."""

    card: str
    set: str
    ctx: ContextDeck
    cands: list[str]
    base: int
    single: dict[str, int]

    def delta(self, bank: DeckBank, name: str) -> float:
        return bank.score(self.single[name]) - bank.score(self.base)

    def ladder(self, bank: DeckBank, cards: list[str]) -> list[int]:
        """The decks with ``cards[:k]`` in the k worst fillers, k in ``COPIES``."""
        f = self.ctx.fillers
        return [bank.add(swapped(self.ctx.names, {f[j]: cards[j] for j in range(k)}))
                for k in COPIES]


def hosts(d: ContextDeck, card: str, colors: frozenset[str]) -> bool:
    """Whether ``d`` can host ``card``'s ladder: without it, with room for every
    copy, on its colours."""
    return card not in d.nameset and len(d.fillers) >= len(COPIES) and d.on_colour(colors)


def b_contexts(setup: Setup, c: dict, n_ctx: int) -> list[ContextDeck]:
    """The set's decks that can host the card's ladder, preferred methods first."""
    colors = setup.book.get(c["card"]).colors
    decks = [d for d in setup.decks_by_set.get(c["set"], []) if hosts(d, c["card"], colors)]
    return sorted(decks, key=lambda d: (not d.preferred, d.did))[:n_ctx]


def b_unit(setup: Setup, c: dict, ctx: ContextDeck, n_cand: int) -> BUnit | None:
    """The unit's single swaps, None with fewer than ``MIN_CANDS`` candidates."""
    a = c["card"]
    cands = sorted((-freq, name) for name, freq in setup.pool_cards(c["set"], ctx) if name != a)
    cand_names = [n for _, n in cands[:n_cand]]
    if len(cand_names) < MIN_CANDS:
        return None
    bank, slot = setup.bank, ctx.fillers[0]
    base = bank.add(ctx.names)
    single = {n: bank.add(swapped(ctx.names, {slot: n})) for n in [a] + cand_names}
    return BUnit(a, c["set"], ctx, cand_names, base, single)


def probe_b_prepass(cards: list[dict], setup: Setup, n_ctx: int, n_cand: int) -> list[BUnit]:
    units = (b_unit(setup, c, ctx, n_cand) for c in cards for ctx in b_contexts(setup, c, n_ctx))
    return [u for u in units if u is not None]


@dataclass(frozen=True)
class BLadder:
    """A unit's copies ladder and its ladder of marginal-matched distinct cards."""

    unit: BUnit
    d_a: float
    matched_d: list[float]
    copies: list[int]
    distinct: list[int]


def probe_b_ladders(units: list[BUnit], bank: DeckBank) -> list[BLadder]:
    """Each unit's ladders, its distinct cards the candidates whose single-swap
    marginal is nearest A's."""
    out = []
    for u in units:
        d_a = u.delta(bank, u.card)
        nearest = sorted((abs(u.delta(bank, n) - d_a), n) for n in u.cands)
        matched = [n for _, n in nearest[:len(COPIES)]]
        out.append(BLadder(u, d_a, [u.delta(bank, n) for n in matched],
                           u.ladder(bank, [u.card] * len(COPIES)), u.ladder(bank, matched)))
    return out


def b_row(lad: BLadder, bank: DeckBank) -> dict:
    u = lad.unit
    s0 = bank.score(u.base)
    cop = [s0] + [bank.score(k) for k in lad.copies]
    dis = [s0] + [bank.score(k) for k in lad.distinct]
    return {
        "card": u.card, "set": u.set, "ctx": u.ctx.did,
        "single_delta": lad.d_a,
        "match_err": float(np.mean([abs(d - lad.d_a) for d in lad.matched_d])),
        "copy_marg": [cop[k] - cop[k - 1] for k in COPIES],
        "dist_marg": [dis[k] - dis[k - 1] for k in COPIES],
        "copy_total": cop[-1] - cop[0],
        "dist_total": dis[-1] - dis[0],
    }


def by_k(rows: list[dict]) -> dict:
    out = {}
    for k in COPIES:
        cm = [r["copy_marg"][k - 1] for r in rows]
        dm = [r["dist_marg"][k - 1] for r in rows]
        out[k] = {"copy": summarize(cm), "distinct": summarize(dm),
                  "copy_minus_distinct": summarize([a - b for a, b in zip(cm, dm)])}
    return out


def analyze_b(ladders: list[BLadder], bank: DeckBank) -> dict:
    rows = [b_row(lad, bank) for lad in ladders]
    return {
        "n_units": len(rows),
        "n_cards": len({r["card"] for r in rows}),
        "match_err": summarize([r["match_err"] for r in rows]),
        "by_k": by_k(rows),
        "totals": {
            "copy": summarize([r["copy_total"] for r in rows]),
            "distinct": summarize([r["dist_total"] for r in rows]),
            "copy_minus_distinct": summarize(
                [r["copy_total"] - r["dist_total"] for r in rows]),
        },
        "per_unit": rows,
    }
