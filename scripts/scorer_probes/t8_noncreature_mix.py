"""T8: which noncreature archetypes reach the deck, overall and per color.

A gen4-512 deck holds 23 nonland cards and about 19 creatures, so the noncreature
slots are scarce. This probe asks what fills them. It reads the 10,000 aligned
(pool, deck) pairs of the gen-4 corpus, classifies every noncreature nonland
card in each pool into one archetype, and compares what was available with what
was taken.

Three numbers per archetype:

  share      of the noncreature slots the builder filled
  take rate  chosen / available, over pool cards the deck could legally cast
             (colors subset of the deck's colors; colorless always eligible)
  lift       take rate divided by the take rate expected from the card's
             winnability label, mana value, and color count alone

The take rate answers "does the builder pick these". The lift answers the
harder question: does it pick them for being that archetype, or only for being
good cards that happen to be that archetype. Expected take rates come from
strata of (label quintile x MV bucket x mono/multicolor) measured over every
eligible noncreature card, so lift 1.0 means "taken exactly as often as any
other noncreature card of the same quality and cost".

Availability is counted in the same on-color way as inclusion, so a color's
numbers describe decks that actually play that color.

Writes t8_noncreature_mix.csv and t8_report.md. Read-only w.r.t. the repo and
the Y: drive.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _domain.card import Card
from _domain.card_rules import interaction_kind, residual_trick, trick_rule, value_kind
from _lib.csvio import write_csv
from _lib.probe_run import add_out_dir_argument, run_probe
from scorer_probes import probe_lib as pl
from scorer_probes.probe_lib import CardBook, CardInfo, ColourSource

from price_predictor.domain.value_objects import WUBRG
from sealed.infrastructure.pool_file_reader import parse_generated_decks, parse_pools

OUT_CSV = "t8_noncreature_mix.csv"
OUT_MD = "t8_report.md"

# Archetype classification, applied to noncreature nonland cards only, first
# match wins. Ordering matters: a pump aura that also pacifies is removal, an
# instant that draws and deals damage is removal. The families group the
# detail rows for the color tables.

DETAIL_TO_FAMILY = {
    "sweeper": "removal",
    "removal (destroy/exile)": "removal",
    "removal (damage)": "removal",
    "removal (fight)": "removal",
    "removal (shrink)": "removal",
    "removal (lockdown)": "removal",
    "removal (edict)": "removal",
    "utility removal (artifact/ench/land)": "utility removal",
    "fog": "fog",
    "mill": "mill",
    "bounce": "bounce",
    "counterspell": "counterspell",
    "combat trick": "combat trick",
    "buff (aura/equipment)": "buff",
    "card draw": "card draw",
    "discard": "discard",
    "token maker": "token maker",
    "ramp / fixing": "ramp / fixing",
    "lifegain": "lifegain",
    "recursion": "recursion",
    "planeswalker": "planeswalker",
    "other": "other",
}


def _planeswalker(card: Card) -> str | None:
    return "planeswalker" if card.is_planeswalker else None


def _removal(card: Card) -> str | None:
    return card.removal_kind


def _interaction(card: Card) -> str | None:
    return interaction_kind(card.body)


def _trick(card: Card) -> str | None:
    hit = trick_rule(card.body, card.is_instant, card.is_artifact_or_enchantment)
    return "combat trick" if hit else None


def _buff(card: Card) -> str | None:
    return "buff (aura/equipment)" if card.is_creature_buff else None


def _value(card: Card) -> str | None:
    return value_kind(card.body)


def _residual_trick(card: Card) -> str | None:
    return "combat trick" if card.is_instant and residual_trick(card.body) else None


# Each rule gives the card's archetype or None; the first that gives one wins.
ARCHETYPE_RULES = (
    ("planeswalker", _planeswalker),
    # Card.removal_kind: sweeper, destroy/exile, fight, damage, shrink, edict,
    # lockdown, in that order (mass before spot, kill before shrink)
    ("removal", _removal),
    # utility removal, counterspell, bounce, recursion, fog, mill
    ("interaction", _interaction),
    ("combat trick", _trick),
    ("buff", _buff),                       # any creature aura left is a buff
    # card draw, discard, token maker, ramp / fixing, lifegain
    ("value", _value),
    # an instant targeting a creature that nothing above claimed
    ("residual trick", _residual_trick),
)


def classify(card: Card) -> str:
    """One archetype per noncreature nonland card: the first of
    ``ARCHETYPE_RULES`` that matches, "other" when none does."""
    return next((kind for _, rule in ARCHETYPE_RULES if (kind := rule(card))), "other")


@dataclass(frozen=True, eq=False)
class NoncreatureInfo(CardInfo):
    """A ``CardInfo`` with ``is_land`` read from the (front face's) type line
    and the card's archetype: "creature", "land" or its ``classify`` class."""

    detail: str = ""


class Book(CardBook):
    """Card facts as this probe reads them: colours from the cost pips, kind from
    the (front face's) type line, and the noncreature archetype."""

    def __init__(self, probe: pl.Probe, winnability_labels: dict):
        super().__init__(probe, winnability_labels, colors_from=ColourSource.PIPS)

    def _build(self, name: str) -> NoncreatureInfo | None:
        info = super()._build(name)
        if info is None:
            return None
        card = info.card
        facts = {f.name: getattr(info, f.name) for f in fields(info)}
        return NoncreatureInfo(**{**facts, "is_land": card.is_land},
                               detail=("creature" if card.is_creature else
                                       "land" if card.is_land else classify(card)))


def _ratio(num: float, den: float) -> float:
    """``num / den``, NaN for an empty tally (no cards, or none expected taken)."""
    return num / den if den else float("nan")


@dataclass
class TakeTally:
    """Pool copies available, copies taken and copies expected taken."""

    avail: int = 0
    taken: int = 0
    expected: float = 0.0

    def add(self, row: dict) -> None:
        self.avail += row["avail"]
        self.taken += row["taken"]
        self.expected += row["expected"]

    @property
    def rate(self) -> float:
        return _ratio(self.taken, self.avail)

    @property
    def lift(self) -> float:
        return _ratio(self.taken, self.expected)


@dataclass(frozen=True)
class DeckView:
    """One built deck as the pool loop reads it."""

    index: int
    set_code: str
    counts: Counter
    colors: frozenset[str]


@dataclass
class Collected:
    """What ``collect`` reads off the aligned pairs.

    ``rows`` holds one row per (deck, eligible noncreature pool card); ``slots``
    the noncreature deck slots by detail archetype, ``slots_by_color`` the same
    over mono-coloured and colourless cards only, so that a colour's slot shares
    and its take rates are counted over the same cards; ``deck_shape`` each
    deck's (creatures, noncreature spells); ``creatures`` the on-colour creature
    availability and inclusions.
    """

    rows: list[dict] = field(default_factory=list)
    slots: Counter = field(default_factory=Counter)
    slots_by_color: defaultdict = field(default_factory=lambda: defaultdict(Counter))
    deck_shape: list[tuple[int, int]] = field(default_factory=list)
    creatures: TakeTally = field(default_factory=TakeTally)

    def add_pair(self, book: Book, index: int, pool: list[str], deck_rec) -> None:
        counts = Counter(pl.nonbasic(deck_rec.cards))
        deck = DeckView(index, deck_rec.set_code, counts, self._count_deck(book, counts))
        for name, avail in Counter(pool).items():
            self._add_choice(book.get(name), name, avail, deck)

    def _count_deck(self, book: Book, counts: Counter) -> frozenset[str]:
        """Count the deck's slots and shape; return its colours."""
        colors: set[str] = set()
        shape = [0, 0]
        for name, k in counts.items():
            f = book.get(name)
            if f is None:
                continue
            colors |= f.colors
            if not f.is_land:
                shape[0 if f.is_creature else 1] += k
                self._count_slot(f, k)
        self.deck_shape.append((shape[0], shape[1]))
        return frozenset(colors)

    def _count_slot(self, f: NoncreatureInfo, k: int) -> None:
        if f.is_creature:
            return
        self.slots[f.detail] += k
        if len(f.colors) <= 1:
            self.slots_by_color["".join(f.colors) or "C"][f.detail] += k

    def _add_choice(self, f: NoncreatureInfo | None, name: str, avail: int,
                    deck: DeckView) -> None:
        if f is None or f.is_land:
            return
        if not f.colors <= deck.colors:
            return              # uncastable in this deck: not a real choice
        taken = min(deck.counts.get(name, 0), avail)
        if f.is_creature:
            self.creatures.avail += avail
            self.creatures.taken += taken
            return
        self.rows.append({
            "deck": deck.index, "set": deck.set_code, "name": name, "detail": f.detail,
            "family": DETAIL_TO_FAMILY[f.detail],
            "colors": "".join(sorted(f.colors)) or "C",
            "n_colors": len(f.colors), "mv": f.mv, "label": f.q,
            "avail": avail, "taken": taken,
            "deck_colors": "".join(sorted(deck.colors)),
        })


def collect(book: Book, corpus: pl.ContextCorpus, limit: int | None) -> Collected:
    """Read the aligned (pool, deck) pairs into a ``Collected``."""
    pools = parse_pools(corpus.pools, limit=limit)
    decks = parse_generated_decks(corpus.decks, limit=limit)
    if len(pools) != len(decks):
        raise SystemExit(f"corpus misalignment: {len(pools)} pools vs {len(decks)} decks")
    out = Collected()
    for i, (pool_rec, deck_rec) in enumerate(zip(pools, decks)):
        if pool_rec.set_code != deck_rec.set_code:
            raise SystemExit(f"line {i}: pool set {pool_rec.set_code} != deck set "
                             f"{deck_rec.set_code}")
        out.add_pair(book, i, pool_rec.cards, deck_rec)
    return out


def add_expected(rows):
    """Expected take rate per card from (label quintile x MV bucket x mono/multi).

    Cards with no winnability label get their own quintile bucket rather than
    being dropped, so shares and take rates cover the whole corpus.
    """
    labels = np.array([r["label"] for r in rows if r["label"] is not None], dtype=float)
    cuts = np.quantile(labels, [0.2, 0.4, 0.6, 0.8])

    def stratum(r):
        q = -1 if r["label"] is None else int(np.searchsorted(cuts, r["label"]))
        mv = r["mv"]
        mvb = 0 if mv <= 2 else 1 if mv == 3 else 2 if mv == 4 else 3
        return (q, mvb, min(r["n_colors"], 2))

    num = Counter()
    den = Counter()
    for r in rows:
        s = stratum(r)
        num[s] += r["taken"]
        den[s] += r["avail"]
    for r in rows:
        s = stratum(r)
        r["expected"] = r["avail"] * num[s] / den[s]
    return rows


def table(rows, key, min_avail=200) -> list[tuple[str, TakeTally]]:
    """The rows tallied by ``key``, keys with ``min_avail`` copies, best take rate first."""
    tallies: dict[str, TakeTally] = {}
    for r in rows:
        tallies.setdefault(r[key], TakeTally()).add(r)
    out = [(k, t) for k, t in tallies.items() if t.avail >= min_avail]
    out.sort(key=lambda kt: -kt[1].rate)
    return out


def by_label_rank(rows, depth=6):
    """Take rate by within-deck label rank, removal against everything else.

    Separates two readings of removal's lift. If the preference were front-loaded
    — the deck wants its first two answers and is indifferent after — lift would
    decay with rank. If it is a flat per-card edge, lift holds or grows.
    """
    per_deck = defaultdict(list)
    for r in rows:
        if r["label"] is not None:
            per_deck[r["deck"]].append(r)
    ranks = {key: [TakeTally() for _ in range(depth)] for key in ("removal", "rest")}
    for rs in per_deck.values():
        _tally_ranks(rs, ranks)
    lines = ["| label rank in pool | removal take | removal lift | other take | other lift |",
             "|---|---|---|---|---|"]
    for i, (a, b) in enumerate(zip(ranks["removal"], ranks["rest"]), 1):
        lines.append(f"| {i} | {_ratio(100 * a.taken, a.avail):.1f}% | {a.lift:.2f} | "
                     f"{_ratio(100 * b.taken, b.avail):.1f}% | {b.lift:.2f} |")
    return "\n".join(lines)


def _tally_ranks(deck_rows: list[dict], ranks: dict[str, list[TakeTally]]) -> None:
    """Add one deck's removal and other cards, best label first, to ``ranks``."""
    for key, tallies in ranks.items():
        sub = sorted((r for r in deck_rows if (r["family"] == "removal") == (key == "removal")),
                     key=lambda r: -r["label"])
        for tally, r in zip(tallies, sub):
            tally.add(r)


def family_slots(slots: Counter) -> Counter:
    """Detail-archetype slot counts summed by family."""
    out = Counter()
    for d, k in slots.items():
        out[DETAIL_TO_FAMILY[d]] += k
    return out


def archetype_table(out: list[tuple[str, TakeTally]], slots: Counter, total_slots: int) -> str:
    lines = ["| archetype | available | taken | take rate | lift | share of slots |",
             "|---|---|---|---|---|---|"]
    for k, t in out:
        share = f"{100 * slots.get(k, 0) / total_slots:.1f}%" if total_slots else ""
        lines.append(f"| {k} | {t.avail} | {t.taken} | {100 * t.rate:.1f}% | {t.lift:.2f} "
                     f"| {share} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    pl.add_scorer_arguments(ap)
    pl.add_context_corpus_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit", type=int, default=None, help="pool/deck pairs to read")
    ap.add_argument("--smoke", action="store_true", help="300 pairs, CPU")
    ap.add_argument("--audit", type=int, default=0,
                    help="print the N most-available cards still classed 'other'")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    limit = 300 if args.smoke else args.limit

    probe = pl.Probe.from_args(args, device="cpu")      # no scoring here, only the locator
    book = Book.from_args(probe, args)
    got = collect(book, pl.ContextCorpus.from_args(args), limit)
    add_expected(got.rows)

    if args.audit:
        print_audit(probe, got.rows, args.audit)
        return

    md = report(got)
    out_md, out_csv = args.out_dir / OUT_MD, args.out_dir / OUT_CSV
    out_md.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    write_csv(out_csv, got.rows)
    print(f"\nwrote {out_csv} ({len(got.rows)} rows) and {out_md}")


def print_audit(probe: pl.Probe, rows: list[dict], n: int) -> None:
    """The ``n`` most-available cards still classed 'other', with their text."""
    seen = Counter()
    for r in rows:
        if r["detail"] == "other":
            seen[r["name"]] += r["avail"]
    print(f"=== {len(seen)} distinct cards still 'other' ===")
    for name, k in seen.most_common(n):
        rec = probe.locator.load_text(name)
        body = " / ".join(ln.split(":", 1)[1].strip()
                          for ln in rec.text.lower().splitlines()
                          if ln.startswith(("spell", "static", "triggered", "activated")))
        print(f"{k:5d} {name:<34} {body[:120]}")


def report(got: Collected) -> list[str]:
    """The report's markdown lines."""
    rows, shape, slots = got.rows, got.deck_shape, got.slots
    mean_cr = np.mean([c for c, _ in shape])
    mean_nc = np.mean([n for _, n in shape])
    total_slots = sum(slots.values())
    cr = got.creatures
    nc_av = sum(r["avail"] for r in rows)
    nc_tk = sum(r["taken"] for r in rows)
    return ["# T8: what fills the noncreature slots\n",
            f"{len(shape)} gen4-512 decks, {len(rows)} (deck, eligible card) choices.",
            f"Mean deck: {mean_cr:.1f} creatures, {mean_nc:.1f} noncreature spells.",
            f"On-color take rate: creatures {100 * cr.taken / cr.avail:.1f}% "
            f"({cr.taken}/{cr.avail}), noncreature spells "
            f"{100 * nc_tk / nc_av:.1f}% ({nc_tk}/{nc_av}).\n",
            "## By family\n",
            archetype_table(table(rows, "family"), family_slots(slots), total_slots),
            "\n## By archetype\n",
            archetype_table(table(rows, "detail"), slots, total_slots),
            "\n## Removal's edge by depth (does the preference front-load?)\n",
            by_label_rank(rows),
            # per-color: mono-colored cards only, so a color's row is that color's cards
            "\n## By color (mono-colored noncreature cards, and colorless)\n",
            *color_sections(rows, got.slots_by_color)]


def color_sections(rows: list[dict], slots_by_color: defaultdict) -> list[str]:
    md = []
    for col in list(WUBRG) + ["C"]:
        sub = [r for r in rows if r["colors"] == col]
        if not sub:
            continue
        cs = slots_by_color[col]
        n_slots = sum(cs.values())
        md.append(f"\n### {col} (n={len(sub)} choices, {n_slots} slots filled)\n")
        md.append(archetype_table(table(sub, "family", min_avail=100), family_slots(cs), n_slots))
    return md


if __name__ == "__main__":
    sys.exit(main())
