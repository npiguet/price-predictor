"""T3: controlled shape ladders (H1 / H2 / H3 / H4 / H27 / H7).

Each ladder takes a real (pool, deck) context and walks the deck along ONE
shape axis by swapping cards drawn from that pool's own leftovers, holding
everything else as fixed as the pool allows:

    A  color count      k = 0..4 on-color spells -> mono-colored spells of a new color
    B  creatures        k = -4..+4 non-creature <-> creature (MV-matched)
    C  curve shift      k = -4..+4 spells -> same-color spells >=2 MV cheaper / pricier
    D  mean-preserving  {3,3} -> {2,4} spread (and the reverse) vs a same-MV control
    E  splash threshold 1..3 single-pip spells of a 3rd color added to a 2-color deck
    F  fixing x splash  2x2: base / +splash spell / +fixer land / both

Every rung is scored fresh; deltas are paired against that context's own rung 0,
so the per-rung t-stat IS mean/SE of the paired difference. Hybrid and phyrexian
cards ('/' in the mana cost line) are excluded everywhere -- they would corrupt
the pip counts the realized-color and splash measures depend on.

Writes t3_ladders.csv (ladder, context_id, rung, realized_x, score, delta) and
prints one summary table per ladder. Read-only w.r.t. the repo and Y:.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.csvio import write_csv
from _lib.markdown import banner
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import Summary, mean_se
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import (
    CardBook,
    CardInfo,
    Context,
    ContextStream,
    DeckBank,
    Preset,
    deck_pips,
    swapped,
)

from price_predictor.domain.value_objects import WUBRG

OUT_NAME = "t3_ladders.csv"
COLUMNS = ["ladder", "context_id", "rung", "realized_x", "score", "delta"]
SEED = 42
SIZES = {"contexts": Preset(250, 20), "device": Preset(None, "cpu")}
SCAN_FACTOR = 12        # --scan's default: contexts examined per wanted context
MAX_SWAPS = 4           # rungs each side of the deck as built (ladders A-C)
MAX_SPLASH = 3          # splash cards ladder E adds


# ── sampling ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Sampled:
    """A context and whether ladders E (splash) and F (fixing) can use it."""

    ctx: Context
    splash: bool
    fixing: bool


class ContextSampler:
    """Ladders A-D take the first ``n_ctx`` contexts. Ladders E and F are
    conditioned on the deck being exactly 2-colour (and, for F, on a
    3rd-colour fixer land surviving in the pool) -- only ~23% and ~10% of
    contexts qualify. Rather than reporting n=25 for F, the sampler keeps
    scanning past the base block for eligible contexts until each ladder hits
    its target (``n_ef``) or ``scan_cap`` contexts have been examined."""

    def __init__(self, n_ctx: int, n_ef: int, scan_cap: int):
        self.n_ctx, self.scan_cap = n_ctx, scan_cap
        self.base: list[Sampled] = []
        self.extra: list[Sampled] = []
        self.need_e = self.need_f = n_ef
        self.scanned = 0

    @property
    def filled(self) -> bool:
        return len(self.base) >= self.n_ctx and self.need_e <= 0 and self.need_f <= 0

    @property
    def done(self) -> bool:
        return self.scanned >= self.scan_cap or self.filled

    def wanted(self, s: Sampled) -> bool:
        return (s.splash and self.need_e > 0) or (s.fixing and self.need_f > 0)

    def offer(self, s: Sampled) -> None:
        self.scanned += 1
        if len(self.base) < self.n_ctx:
            self.base.append(s)
        elif self.wanted(s):
            self.extra.append(s)
        else:
            return
        self.need_e -= int(s.splash)
        self.need_f -= int(s.fixing)

    def take(self, stream: Iterator[Context], book: CardBook) -> None:
        while not self.done:
            ctx = next(stream, None)
            if ctx is None:
                return
            self.offer(Sampled(ctx, *splash_eligibility(ctx, book)))


def sample_contexts(sampler: ContextSampler, book: CardBook, corpus: pl.ContextCorpus,
                    rng: random.Random) -> ContextSampler:
    """Fill ``sampler`` from the corpus's resolvable contexts."""
    stream = ContextStream(book, corpus, rng)
    sampler.take(iter(stream), book)
    everyone = sampler.base + sampler.extra
    print(f"sampled {len(sampler.base)} base contexts (+{len(sampler.extra)} extra for E/F) "
          f"over {len({s.ctx.set_code for s in everyone})} sets; scanned {sampler.scanned}, "
          f"{stream.skipped} unresolvable", flush=True)
    return sampler


# ── deck and pool cards ───────────────────────────────────────────────────


def pool_cards(ctx: Context, book: CardBook, pred: Callable[[CardInfo], bool]) -> list[str]:
    """Remaining-pool names WITH multiplicity, non-hybrid, matching pred."""
    out: list[str] = []
    for name, cnt in sorted(ctx.avail.items()):
        info = book.get(name)
        if not info.hybrid and pred(info):
            out.extend([name] * cnt)
    return out


def best_first(book: CardBook, names: list[str]) -> list[str]:
    return sorted(names, key=lambda n: -book.get(n).qv)


def deck_spell_idx(ctx: Context, book: CardBook) -> list[int]:
    """Indices of non-land, non-hybrid deck cards (legal swap-out slots)."""
    return [i for i, n in enumerate(ctx.deck)
            if not book.get(n).is_land and not book.get(n).hybrid]


def worst_first(ctx: Context, book: CardBook, slots: list[int]) -> list[int]:
    return sorted(slots, key=lambda i: book.get(ctx.deck[i]).qv)


def on_colour_outs(ctx: Context, book: CardBook) -> list[int]:
    """The deck's coloured on-colour spell slots, lowest label first."""
    main = set(ctx.main)
    return worst_first(ctx, book, [i for i in deck_spell_idx(ctx, book)
                                   if book.get(ctx.deck[i]).colors
                                   and book.get(ctx.deck[i]).colors <= main])


def spell_of(main: set[str], creature: bool, info: CardInfo) -> bool:
    """An on-colour nonland card that is (or is not) a creature."""
    return not info.is_land and info.is_creature == creature and info.colors <= main


def mono_spell(colour: str, info: CardInfo) -> bool:
    return not info.is_land and info.colors == frozenset(colour)


def single_pip_spell(colour: str, info: CardInfo) -> bool:
    return mono_spell(colour, info) and info.pips.sum() == 1


def makes(colour: str, info: CardInfo) -> bool:
    """A land producing ``colour``."""
    return info.is_land and colour in info.produces


def is_spell(info: CardInfo) -> bool:
    return not info.is_land


# ── swap keys: a sort key (lower = better) or None to reject a pairing ────


def mv_tier(out_i: CardInfo, cand: CardInfo, tight: float = 1.0, loose: float = 2.0):
    """0 = |dMV| <= tight (preferred), 1 = <= loose (relaxed), None = reject."""
    d = abs(cand.mv - out_i.mv)
    if d <= tight:
        return 0
    if d <= loose:
        return 1
    return None


def color_tier(out_i: CardInfo, cand: CardInfo, main: set):
    """0 = identical color set, 1 = merely on-color, None = reject."""
    if cand.colors == out_i.colors:
        return 0
    if cand.colors <= main:
        return 1
    return None


def mv_matched(oi: CardInfo, ci: CardInfo):
    """Ladder B: nearest MV tier, then the best label."""
    t = mv_tier(oi, ci)
    return None if t is None else (t, -ci.qv)


def colour_matched(main: set[str], oi: CardInfo, ci: CardInfo):
    """Colour tier, then same creature-ness, then the nearest label."""
    ct = color_tier(oi, ci, main)
    if ct is None:
        return None
    return ct, 0 if ci.is_creature == oi.is_creature else 1, abs(ci.qv - oi.qv)


@dataclass(frozen=True)
class CurveShift:
    """Ladder C: a candidate at least 2 MV cheaper (``direction`` -1) or
    pricier (+1), colour-matched."""

    direction: int
    main: frozenset[str]

    def __call__(self, oi: CardInfo, ci: CardInfo):
        shifted = ci.mv <= oi.mv - 2 if self.direction < 0 else ci.mv >= oi.mv + 2
        return colour_matched(self.main, oi, ci) if shifted else None


@dataclass(frozen=True)
class AtMV:
    """Ladder D: a candidate of mana value ``mv`` (the swapped-out card's own
    when None), colour-matched."""

    main: frozenset[str]
    mv: float | None = None

    def __call__(self, oi: CardInfo, ci: CardInfo):
        target = oi.mv if self.mv is None else self.mv
        return colour_matched(self.main, oi, ci) if ci.mv == target else None


class Pool:
    """Swap-in candidates: pool card names, picked greedily by a swap key."""

    def __init__(self, book: CardBook, names: list[str]):
        self.book, self.names = book, names

    def pick(self, out_info: CardInfo, key, used: set[int] = frozenset()) -> int | None:
        """The index of the best unused candidate for ``out_info`` (the first on
        a tie), None when the key rejects them all."""
        found = [(k, j) for k, j in ((key(out_info, self.book.get(n)), j)
                                     for j, n in enumerate(self.names) if j not in used)
                 if k is not None]
        return min(found)[1] if found else None

    def pairs(self, deck: list[str], outs: list[int], kmax: int, key) -> list[tuple[int, str]]:
        """Greedily match swap-out slots to candidates. Out slots are consumed in
        the order given; one with no legal candidate is skipped (the next is
        tried) rather than ending the matching."""
        used: set[int] = set()
        pairs: list[tuple[int, str]] = []
        for i in outs:
            if len(pairs) >= kmax:
                break
            j = self.pick(self.book.get(deck[i]), key, used)
            if j is not None:
                used.add(j)
                pairs.append((i, self.names[j]))
        return pairs

    def count_mv(self, mv: float) -> int:
        return sum(1 for n in self.names if self.book.get(n).mv == mv)


# ── realized-shape measures ───────────────────────────────────────────────


class Shape:
    """What a ladder rung realizes, measured on its deck."""

    def __init__(self, book: CardBook):
        self.book = book

    def colours(self, deck: list[str]) -> float:
        return float((deck_pips(self.book, deck) > 0).sum())

    def creatures(self, deck: list[str]) -> float:
        return float(sum(1 for n in deck
                         if self.book.get(n).is_creature and not self.book.get(n).is_land))

    def spell_mvs(self, deck: list[str]) -> list[float]:
        return [self.book.get(n).mv for n in deck if not self.book.get(n).is_land]

    def mean_mv(self, deck: list[str]) -> float:
        mvs = self.spell_mvs(deck)
        return float(np.mean(mvs)) if mvs else float("nan")

    def var_mv(self, deck: list[str]) -> float:
        mvs = self.spell_mvs(deck)
        return float(np.var(mvs)) if mvs else float("nan")

    def pips_of(self, colour: str) -> Callable[[list[str]], float]:
        idx = WUBRG.index(colour)
        return lambda deck: float(deck_pips(self.book, deck)[idx])


@dataclass(frozen=True)
class Rung:
    """One deck of a ladder: its rung, the shape it realizes and its cards."""

    rung: int
    realized_x: float
    names: list[str]


def walk(deck: list[str], pairs: list[tuple[int, str]], measure, sign: int = 1) -> list[Rung]:
    """The rungs taking the first k swaps, k = 1..len(pairs), at rung sign*k."""
    out = []
    for k in range(1, len(pairs) + 1):
        names = swapped(deck, dict(pairs[:k]))
        out.append(Rung(sign * k, measure(names), names))
    return out


def as_built(deck: list[str], measure) -> Rung:
    return Rung(0, measure(deck), list(deck))


@dataclass(frozen=True)
class Kit:
    """What every ladder builds with."""

    book: CardBook
    shape: Shape
    rng: random.Random


# ── the ladders ───────────────────────────────────────────────────────────


def new_colour_spells(ctx: Context, book: CardBook) -> list[str]:
    """The pool's mono-coloured spells of the off-colour with the most of them,
    best first."""
    best: list[str] = []
    for colour in WUBRG:
        if colour in ctx.main:
            continue
        cands = best_first(book, pool_cards(ctx, book, partial(mono_spell, colour)))
        if len(cands) > len(best):
            best = cands
    return best


def ladder_color(ctx: Context, kit: Kit) -> list[Rung]:
    """H1: add a whole new color, k spells at a time."""
    outs = on_colour_outs(ctx, kit.book)
    if not outs:
        return []
    cands = new_colour_spells(ctx, kit.book)
    if not cands:
        return []
    kmax = min(MAX_SWAPS, len(outs), len(cands))
    measure = kit.shape.colours
    return [as_built(ctx.deck, measure), *walk(ctx.deck, list(zip(outs, cands))[:kmax], measure)]


def creature_slots(ctx: Context, book: CardBook, creature: bool) -> list[int]:
    return worst_first(ctx, book, [i for i in deck_spell_idx(ctx, book)
                                   if book.get(ctx.deck[i]).is_creature == creature])


def ladder_creature(ctx: Context, kit: Kit) -> list[Rung]:
    """H2: trade non-creature spells for creatures and back, MV-matched."""
    book, deck, main = kit.book, ctx.deck, set(ctx.main)
    creatures = Pool(book, best_first(book, pool_cards(ctx, book,
                                                       partial(spell_of, main, True))))
    others = Pool(book, best_first(book, pool_cards(ctx, book, partial(spell_of, main, False))))
    up = creatures.pairs(deck, creature_slots(ctx, book, False), MAX_SWAPS, mv_matched)
    down = others.pairs(deck, creature_slots(ctx, book, True), MAX_SWAPS, mv_matched)
    if not up and not down:
        return []
    measure = kit.shape.creatures
    return [as_built(deck, measure), *walk(deck, up, measure), *walk(deck, down, measure, -1)]


def ladder_curve(ctx: Context, kit: Kit) -> list[Rung]:
    """H3: shift the curve down / up by >=2 MV per swap, q-matched."""
    book, deck, main = kit.book, ctx.deck, frozenset(ctx.main)
    spells = deck_spell_idx(ctx, book)
    pool = Pool(book, pool_cards(ctx, book, is_spell))
    # cheapen the most expensive slots first; inflate the cheapest first
    cheap_outs = sorted(spells, key=lambda i: -book.get(deck[i]).mv)
    pricey_outs = sorted(spells, key=lambda i: book.get(deck[i]).mv)
    down = pool.pairs(deck, cheap_outs, MAX_SWAPS, CurveShift(-1, main))
    up = pool.pairs(deck, pricey_outs, MAX_SWAPS, CurveShift(+1, main))
    if not down and not up:
        return []
    measure = kit.shape.mean_mv
    return [as_built(deck, measure), *walk(deck, down, measure, -1), *walk(deck, up, measure)]


@dataclass(frozen=True)
class SpreadSetup:
    """Ladder D's deck, its swap-out spells and its pool."""

    ctx: Context
    kit: Kit
    spells: list[int]
    pool: Pool

    @classmethod
    def of(cls, ctx: Context, kit: Kit) -> SpreadSetup:
        return cls(ctx, kit, deck_spell_idx(ctx, kit.book),
                   Pool(kit.book, pool_cards(ctx, kit.book, is_spell)))

    def info(self, i: int) -> CardInfo:
        return self.kit.book.get(self.ctx.deck[i])

    def at_mv(self, mv: float) -> list[int]:
        """The deck's swap-out spells of mana value ``mv``, lowest label first."""
        return worst_first(self.ctx, self.kit.book,
                           [i for i in self.spells if self.info(i).mv == mv])

    def key(self, mv: float | None = None) -> AtMV:
        return AtMV(frozenset(self.ctx.main), mv)

    def rung(self, rung: int, pairs: list[tuple[int, str]]) -> Rung:
        names = swapped(self.ctx.deck, dict(pairs))
        return Rung(rung, self.kit.shape.var_mv(names), names)

    def two_swaps(self, a: int, b: int, mvs: tuple[float, float]) -> list[tuple[int, str]] | None:
        """Slots ``a`` and ``b`` swapped for distinct pool spells of ``mvs``."""
        first = self.pool.pick(self.info(a), self.key(mvs[0]))
        if first is None:
            return None
        second = self.pool.pick(self.info(b), self.key(mvs[1]), {first})
        if second is None:
            return None
        return [(a, self.pool.names[first]), (b, self.pool.names[second])]


def spread(setup: SpreadSetup) -> Rung | None:
    """Rung +1: two 3-MV deck spells -> a 2-MV and a 4-MV pool spell."""
    threes = setup.at_mv(3)
    if len(threes) < 2:
        return None
    for a, b in ((threes[0], threes[1]), (threes[1], threes[0])):
        pairs = setup.two_swaps(a, b, (2, 4))
        if pairs is not None:
            return setup.rung(1, pairs)
    return None


def can_compress(twos: list[int], fours: list[int], setup: SpreadSetup) -> bool:
    return bool(twos) and bool(fours) and setup.pool.count_mv(3) >= 2


def compress(setup: SpreadSetup) -> Rung | None:
    """Rung -1: a 2-MV and a 4-MV deck spell -> two 3-MV pool spells."""
    twos, fours = setup.at_mv(2), setup.at_mv(4)
    if not can_compress(twos, fours, setup):
        return None
    pairs = setup.two_swaps(twos[0], fours[0], (3, 3))
    return None if pairs is None else setup.rung(-1, pairs)


def same_mv_control(setup: SpreadSetup) -> Rung | None:
    """Rung +2: two random deck spells -> pool spells of the SAME MV."""
    shuffled = list(setup.spells)
    setup.kit.rng.shuffle(shuffled)
    pairs = setup.pool.pairs(setup.ctx.deck, shuffled, 2, setup.key())
    return setup.rung(2, pairs) if len(pairs) == 2 else None


def ladder_spread(ctx: Context, kit: Kit) -> list[Rung]:
    """H4: mean-preserving spread {3,3} -> {2,4}, its reverse, and a control.

    rung 0 = base, +1 = spread, -1 = compress, +2 = same-MV q-matched control.
    """
    setup = SpreadSetup.of(ctx, kit)
    built = [spread(setup), compress(setup), same_mv_control(setup)]
    variants = [as_built(ctx.deck, kit.shape.var_mv), *[r for r in built if r is not None]]
    return variants if len(variants) > 1 else []


@dataclass(frozen=True)
class SplashSetup:
    """A 3rd colour for a 2-colour deck: its single-pip spells (best first) and
    the pool's lands producing it."""

    colour: str
    spells: list[str]
    lands: list[str]


def splash_options(ctx: Context, book: CardBook) -> Iterator[SplashSetup]:
    for colour in WUBRG:
        if colour in ctx.main:
            continue
        spells = pool_cards(ctx, book, partial(single_pip_spell, colour))
        if spells:
            yield SplashSetup(colour, best_first(book, spells),
                              pool_cards(ctx, book, partial(makes, colour)))


def splash_setup(ctx: Context, book: CardBook, require_land: bool = False) -> SplashSetup | None:
    """The 3rd colour with the most single-pip spells (the first on a tie).

    ``require_land`` restricts the choice to colors that ALSO have a producing
    land left in the pool -- ladder F needs both halves of its 2x2 to exist for
    the same colour, so the colour must be picked jointly rather than by spell
    count alone (picking it by spells first strands F on colours with no fixer).
    """
    options = [o for o in splash_options(ctx, book) if o.lands or not require_land]
    return max(options, key=lambda o: len(o.spells), default=None)


def splash_eligibility(ctx: Context, book: CardBook) -> tuple[bool, bool]:
    """(ladder-E eligible, ladder-F eligible) for this context."""
    if ctx.n_colors != 2:
        return False, False
    return (splash_setup(ctx, book) is not None,
            splash_setup(ctx, book, require_land=True) is not None)


def ladder_splash(ctx: Context, kit: Kit) -> list[Rung]:
    """H27: 1..3 single-pip splash cards into an exactly-2-color deck (one
    ``splash_eligibility`` admits)."""
    setup = splash_setup(ctx, kit.book)
    outs = on_colour_outs(ctx, kit.book)
    kmax = min(MAX_SPLASH, len(outs), len(setup.spells))
    if kmax < 1:
        return []
    measure = kit.shape.pips_of(setup.colour)
    return [as_built(ctx.deck, measure),
            *walk(ctx.deck, list(zip(outs, setup.spells))[:kmax], measure)]


def ladder_fixing(ctx: Context, kit: Kit) -> list[Rung]:
    """H7: 2x2 of one splash spell x one fixer land (the land is ADDED), in an
    exactly-2-colour deck with a fixer for the splash colour."""
    book, deck, main = kit.book, ctx.deck, set(ctx.main)
    setup = splash_setup(ctx, book, require_land=True)
    # prefer a fixer that also produces one of the deck's own colors (a real dual)
    fixer = min(setup.lands, key=lambda n: (-len(book.get(n).produces & main), n))
    outs = on_colour_outs(ctx, book)
    if not outs:
        return []
    with_splash = swapped(deck, {outs[0]: setup.spells[0]})
    decks = (list(deck), with_splash, [*deck, fixer], [*with_splash, fixer])
    return [Rung(k, kit.shape.colours(d), d) for k, d in enumerate(decks)]


# ── reports per ladder ────────────────────────────────────────────────────


def rung_table(rows: list[dict], rx_label: str) -> None:
    rungs = sorted({r["rung"] for r in rows})
    n_ctx = len({r["context_id"] for r in rows})
    print(f"  contexts on ladder: {n_ctx}")
    print(f"  {'rung':>5} {'n':>5} {'mean d':>10} {'SE':>9} {'t vs 0':>8} "
          f"{'mean ' + rx_label:>28}")
    for k in rungs:
        sel = [r for r in rows if r["rung"] == k]
        s = Summary.of([r["delta"] for r in sel])
        rx = float(np.mean([r["realized_x"] for r in sel]))
        print(f"  {k:>5} {s.n:>5} {s.mean:>+10.4f} {s.se:>9.4f} {s.t:>8.2f} {rx:>28.3f}")


def by_realized(rows: list[dict], label: str, binw: float | None = None) -> None:
    print(f"  -- delta by {label}" + (f" (bin width {binw})" if binw else ""))
    keyed: dict[float, list[float]] = {}
    for r in rows:
        x = r["realized_x"]
        if np.isfinite(x):
            k = np.floor(x / binw) * binw if binw else x
            keyed.setdefault(float(k), []).append(r["delta"])
    for k in sorted(keyed):
        m, se, n = mean_se(keyed[k])
        print(f"     {label}={k:>8.2f}  n={n:>5}  mean d={m:>+9.4f} +/- {se:.4f}")


def swapped_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["rung"] != 0]


def report_colors(rows: list[dict]) -> None:
    by_realized(swapped_rows(rows), "n_colors")


def report_creatures(rows: list[dict]) -> None:
    by_realized(rows, "n_creatures")


def report_curve(rows: list[dict]) -> None:
    by_realized(swapped_rows(rows), "mean_mv", binw=0.25)


def deltas_at(rows: list[dict], rung: int) -> list[float]:
    return [r["delta"] for r in rows if r["rung"] == rung]


def spread_cells(rows: list[dict]) -> None:
    print("  -- cell means (1=spread {3,3}->{2,4}, -1=compress, 2=same-MV control)")
    for k, lab in ((1, "spread "), (-1, "compress"), (2, "control ")):
        deltas = deltas_at(rows, k)
        if deltas:
            m, se, n = mean_se(deltas)
            am, ase, _ = mean_se([abs(d) for d in deltas])
            print(f"     {lab} n={n:>4}  mean d={m:>+8.4f} +/- {se:.4f}   "
                  f"mean |d|={am:>7.4f} +/- {ase:.4f}")


def report_spread(rows: list[dict]) -> None:
    spread_cells(rows)
    # paired spread-vs-control on the contexts that have both
    ctrl = {r["context_id"]: r["delta"] for r in rows if r["rung"] == 2}
    for k, lab in ((1, "spread"), (-1, "compress")):
        pair = [abs(r["delta"]) - abs(ctrl[r["context_id"]])
                for r in rows if r["rung"] == k and r["context_id"] in ctrl]
        if pair:
            s = Summary.of(pair)
            print(f"     |{lab}| - |control| paired: n={s.n:>4} {s.mean:>+8.4f} "
                  f"+/- {s.se:.4f}  t={s.t:+.2f}")


def by_context(rows: list[dict], value: str) -> dict[int, dict[int, float]]:
    """``context -> rung -> value``."""
    out: dict[int, dict[int, float]] = {}
    for r in rows:
        out.setdefault(r["context_id"], {})[r["rung"]] = r[value]
    return out


def report_splash(rows: list[dict]) -> None:
    print("  -- marginal delta of the k-th splash card (paired within context)")
    per_ctx = by_context(rows, "delta")
    for k in range(1, MAX_SPLASH + 1):
        marg = [d[k] - d[k - 1] for d in per_ctx.values() if k in d and k - 1 in d]
        if marg:
            s = Summary.of(marg)
            print(f"     card {k}: n={s.n:>4}  marginal={s.mean:>+8.4f} +/- {s.se:.4f}  "
                  f"t={s.t:+.2f}")
    print("     [first card much worse than later ones => threshold;"
          " roughly equal => linear]")


def report_fixing(rows: list[dict]) -> None:
    inter = [c[3] - c[2] - c[1] + c[0] for c in by_context(rows, "score").values()
             if len(c) == 4]
    s = Summary.of(inter)
    print(f"  -- interaction (both - fixer - splash + base): n={s.n}  "
          f"{s.mean:>+.4f} +/- {s.se:.4f}  t={s.t:+.2f}")
    print("     [>0 = the fixer land makes the splash less bad (they cooperate)]")


def is_splash_context(s: Sampled) -> bool:
    return s.splash


def is_fixing_context(s: Sampled) -> bool:
    return s.fixing


@dataclass(frozen=True)
class Ladder:
    """A shape axis: how it builds a context's rungs, what a rung realizes, its
    own report, and (E, F) which sampled contexts it is conditioned on."""

    name: str
    build: Callable[[Context, Kit], list[Rung]]
    rx_label: str
    report: Callable[[list[dict]], None]
    eligible: Callable[[Sampled], bool] | None = None

    def contexts(self, sampler: ContextSampler) -> list[Context]:
        """E and F are conditioned on 2-colour decks (F additionally on a fixer
        land), so they draw on the extra scan and are pre-filtered to eligible
        contexts -- otherwise the attempt cap fills up with contexts the ladder
        can never use, and 'attrition' reports eligibility instead."""
        if self.eligible is None:
            return [s.ctx for s in sampler.base]
        return [s.ctx for s in sampler.base + sampler.extra if self.eligible(s)]


LADDERS = [
    Ladder("A_color", ladder_color, "realized color count", report_colors),
    Ladder("B_creature", ladder_creature, "realized creature count", report_creatures),
    Ladder("C_curve", ladder_curve, "realized mean spell MV", report_curve),
    Ladder("D_spread", ladder_spread, "realized spell-MV variance", report_spread),
    Ladder("E_splash", ladder_splash, "splash pips of the new color", report_splash,
           is_splash_context),
    Ladder("F_fixing", ladder_fixing, "realized color count", report_fixing, is_fixing_context),
]


# ── building, scoring, reporting ──────────────────────────────────────────


@dataclass(frozen=True)
class Variant:
    ladder: str
    context_id: int
    rung: int
    realized_x: float
    names: tuple[str, ...]


@dataclass(frozen=True)
class Built:
    """A ladder's variants and how many contexts it was tried on and kept."""

    ladder: Ladder
    attempted: int
    kept: int
    variants: list[Variant]

    def banner(self) -> str:
        attrition = 1 - self.kept / max(1, self.attempted)
        return (f"LADDER {self.ladder.name}   (attempted {self.attempted} contexts, "
                f"kept {self.kept}, attrition {attrition:.1%})")


def try_build(ladder: Ladder, ctx: Context, kit: Kit) -> list[Rung]:
    try:
        return ladder.build(ctx, kit)
    except Exception as exc:                      # noqa: BLE001
        print(f"  !! {ladder.name} ctx {ctx.cid}: {exc}", flush=True)
        return []


def build_ladder(ladder: Ladder, contexts: list[Context], kit: Kit) -> Built:
    variants: list[Variant] = []
    kept = 0
    for ctx in contexts:
        rungs = try_build(ladder, ctx, kit)
        if len(rungs) >= 2:
            kept += 1
            variants += [Variant(ladder.name, ctx.cid, r.rung, float(r.realized_x),
                                 tuple(sorted(r.names))) for r in rungs]
    print(f"built {ladder.name}: {kept}/{len(contexts)} contexts, "
          f"{len(variants)} variants", flush=True)
    return Built(ladder, len(contexts), kept, variants)


def score_rows(probe: pl.Probe, book: CardBook, variants: list[Variant]) -> list[dict]:
    """One row per variant, its delta paired against its context's rung 0 on
    the same ladder; one forward per DISTINCT deck (rung 0 is shared across
    ladders)."""
    bank = DeckBank(lambda n: book.get(n).emb)
    deck_of = [bank.add(v.names) for v in variants]
    print(f"{len(variants)} variants -> {len(bank.keys)} distinct decks", flush=True)
    bank.score_pending(probe, label="t3")
    scores = [bank.score(i) for i in deck_of]
    base = {(v.ladder, v.context_id): s for v, s in zip(variants, scores) if v.rung == 0}
    return [{"ladder": v.ladder, "context_id": v.context_id, "rung": v.rung,
             "realized_x": round(v.realized_x, 4), "score": round(s, 6),
             "delta": round(s - base[v.ladder, v.context_id], 6)}
            for v, s in zip(variants, scores) if (v.ladder, v.context_id) in base]


def report(all_rows: list[dict], built: list[Built]) -> None:
    by_ladder: dict[str, list[dict]] = {}
    for r in all_rows:
        by_ladder.setdefault(r["ladder"], []).append(r)
    for b in built:
        rows = by_ladder.get(b.ladder.name, [])
        banner(b.banner())
        if not rows:
            print("  no usable contexts")
            continue
        rung_table(rows, b.ladder.rx_label)
        b.ladder.report(rows)


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    pl.add_scorer_arguments(ap)
    pl.add_context_corpus_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--smoke", action="store_true", help="20 contexts on CPU")
    ap.add_argument("--contexts", type=int, default=None, help="default 250; --smoke 20")
    ap.add_argument("--scan", type=int, default=0,
                    help=f"max contexts to examine while filling E/F (default {SCAN_FACTOR}x)")
    ap.add_argument("--device", default=None, help="default: cuda when available; --smoke cpu")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    pl.apply_presets(args, SIZES)
    n_ctx = args.contexts
    rng = random.Random(SEED)
    probe = pl.Probe.from_args(args, device=args.device)
    print(f"device={probe.device} contexts={n_ctx}", flush=True)
    book = CardBook.from_args(probe, args, q_fallback=0.0)
    # n_ctx base contexts, and up to n_ctx for each of ladders E and F
    sampler = ContextSampler(n_ctx, n_ctx, args.scan or SCAN_FACTOR * n_ctx)
    sample_contexts(sampler, book, pl.ContextCorpus.from_args(args), rng)

    kit = Kit(book, Shape(book), rng)
    built = [build_ladder(ladder, ladder.contexts(sampler)[:n_ctx], kit) for ladder in LADDERS]
    rows = score_rows(probe, book, [v for b in built for v in b.variants])

    out = args.out_dir / OUT_NAME
    write_csv(out, rows, COLUMNS)
    print(f"wrote {out} ({len(rows)} rows)", flush=True)

    report(rows, built)


if __name__ == "__main__":
    sys.exit(main())
