"""T4 P-C, removal-share ladder: a deck's removal count pushed from -2 to +3 by
label-matched, on-colour, same-set swaps, each rung paired with a neutral
control making as many swaps without changing the removal count."""

from __future__ import annotations

import random
from dataclasses import dataclass

from scorer_probes.probe_lib import CardBook, CardInfo, DeckBank, Pool, swapped
from scorer_probes.t4_synergy_parts.context import ContextDeck, Setup, summarize

RUNGS = (-2, -1, 1, 2, 3)  # P-C removal-count steps away from the deck as built
MAX_ADDED = max(RUNGS)     # removal nonland cards swapped in, and neutral swaps made
MAX_CUT = -min(RUNGS)      # removal nonland cards swapped out
MIN_REMOVAL_POOL = 3  # removal candidates a deck's set must offer
MIN_OTHER_POOL = 6    # non-removal candidates (rungs < 0 and the neutral swaps)
MIN_BASE_DECKS = 5  # decks a base-removal bin needs to be reported


def label_gap(out_info: CardInfo, cand: CardInfo) -> float:
    """The swap key: the candidate nearest the swapped-out card's label."""
    return abs(cand.qv - out_info.qv)


def c_order(decks: list[ContextDeck], rng: random.Random) -> list[ContextDeck]:
    """Preferred decks first, each group in a seeded random order.

    The first sort fixes a canonical order so the shuffle does not depend on
    how the decks were collected; the second, stable on preference alone,
    moves the preferred decks to the front and keeps the shuffle within each
    group."""
    order = sorted(decks, key=lambda d: (not d.preferred, d.did))
    rng.shuffle(order)
    order.sort(key=lambda d: not d.preferred)
    return order


def worst_first(ctx: ContextDeck, removal: bool) -> list[int]:
    """The deck's removal (or other) nonland card slots, worst label first."""
    infos, names = ctx.infos, ctx.names
    return sorted([i for i in ctx.nonland_idx if infos[i].is_removal == removal],
                  key=lambda i: (infos[i].qv, names[i], i))


@dataclass(frozen=True)
class CUnit:
    """A deck's ladder: bank indices of its rungs and of its neutral swaps."""

    ctx: ContextDeck
    rungs: dict[int, int]
    neutral: dict[int, int]
    base: int


def prefixes(bank: DeckBank, ctx: ContextDeck, pairs: list[tuple[int, str]],
             sign: int) -> dict[int, int]:
    """The decks taking the first k swaps of ``pairs``, at rung sign*k."""
    return {sign * k: bank.add(swapped(ctx.names, dict(pairs[:k])))
            for k in range(1, len(pairs) + 1)}


def c_pools(setup: Setup, ctx: ContextDeck) -> tuple[Pool, Pool]:
    """The removal and the other cards the deck may take in, by name."""
    removal, other = [], []
    for name, _ in setup.pool_cards(ctx.set_code, ctx):
        (removal if setup.book.get(name).is_removal else other).append(name)
    return Pool(setup.book, sorted(removal)), Pool(setup.book, sorted(other))


def c_unit(setup: Setup, ctx: ContextDeck) -> CUnit | None:
    """The deck's rungs, None when it or its set's pool is too thin to climb."""
    rem_slots, non_slots = worst_first(ctx, True), worst_first(ctx, False)
    if len(rem_slots) < MAX_CUT or len(non_slots) < MAX_ADDED:
        return None
    removal, other = c_pools(setup, ctx)
    if len(removal.names) < MIN_REMOVAL_POOL or len(other.names) < MIN_OTHER_POOL:
        return None
    bank = setup.bank
    # r > 0: worst non-removal slots -> label-matched removal from the same set;
    # r < 0: worst removal slots -> label-matched non-removal from the same set
    rungs = {**prefixes(bank, ctx, removal.pairs(ctx.names, non_slots, MAX_ADDED, label_gap), 1),
             **prefixes(bank, ctx, other.pairs(ctx.names, rem_slots, MAX_CUT, label_gap), -1)}
    # neutral control: same number of swaps, removal count unchanged
    neutral = prefixes(bank, ctx, other.pairs(ctx.names, non_slots, MAX_ADDED, label_gap), 1)
    return CUnit(ctx, rungs, neutral, bank.add(ctx.names))


def probe_c(setup: Setup, n_decks: int, rng: random.Random) -> list[CUnit]:
    units = []
    for ctx in c_order(setup.all_decks, rng):
        if len(units) >= n_decks:
            break
        unit = c_unit(setup, ctx)
        if unit is not None:
            units.append(unit)
    return units


def is_removal_nonland(info: CardInfo) -> bool:
    return not info.is_land and info.is_removal


def count_removal(key: tuple, book: CardBook) -> int:
    return sum(1 for n in key if is_removal_nonland(book.get(n)))


def c_row(u: CUnit, bank: DeckBank, book: CardBook) -> dict:
    s0 = bank.score(u.base)
    rung_delta = {r: bank.score(key) - s0 for r, key in u.rungs.items()}
    neutral_delta = {n: bank.score(key) - s0 for n, key in u.neutral.items()}
    return {"ctx": u.ctx.did, "set": u.ctx.set_code, "base_removal": u.ctx.n_removal,
            "n_nonlands": len(u.ctx.nonland_idx), "rung_delta": rung_delta,
            "rung_removal": {r: count_removal(bank.keys[key], book) for r, key in u.rungs.items()},
            "neutral_delta": neutral_delta,
            "net": {r: d - neutral_delta[abs(r)] for r, d in rung_delta.items()}}


def rung_summary(rows: list[dict], r: int) -> dict:
    return {
        "delta": summarize([row["rung_delta"][r] for row in rows]),
        "net_of_neutral": summarize([row["net"][r] for row in rows]),
        "realized_removal": summarize([row["rung_removal"][r] for row in rows]),
        "realized_minus_base": summarize(
            [row["rung_removal"][r] - row["base_removal"] for row in rows]),
    }


def by_base_removal(rows: list[dict]) -> dict[int, dict]:
    """Net delta binned by the deck's own base removal count: is the optimum
    interior, and does it move with where the deck starts?"""
    out = {}
    for b in sorted({r["base_removal"] for r in rows}):
        sel = [r for r in rows if r["base_removal"] == b]
        if len(sel) >= MIN_BASE_DECKS:
            out[b] = {"n": len(sel), "net": {r: summarize([s["net"][r] for s in sel])
                                             for r in RUNGS}}
    return out


def by_rung(rows: list[dict]) -> dict[int, dict]:
    """Each rung's summaries; none without a deck."""
    if not rows:
        return {}
    return {r: rung_summary(rows, r) for r in RUNGS}


def neutral(rows: list[dict]) -> dict[int, dict]:
    """Each neutral swap count's delta; none without a deck."""
    if not rows:
        return {}
    return {n: summarize([row["neutral_delta"][n] for row in rows])
            for n in range(1, MAX_ADDED + 1)}


def analyze_c(units: list[CUnit], bank: DeckBank, book: CardBook) -> dict:
    rows = [c_row(u, bank, book) for u in units]
    return {
        "n_decks": len(rows),
        "by_rung": by_rung(rows),
        "neutral": neutral(rows),
        "base_removal": summarize([r["base_removal"] for r in rows]),
        "removal_share": summarize([r["base_removal"] / r["n_nonlands"] for r in rows]),
        "per_deck": rows,
        "by_base_removal": by_base_removal(rows),
    }
