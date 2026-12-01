"""T4's curated synergy entries (``synergy_pairs.json``): a payoff, its
enablers and a same-set control, resolved against the card book, and the
mismatched enablers P-A's leakage arm borrows from another entry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scorer_probes.probe_lib import CardBook

# mechanism -> family, first keyword hit wins (order matters)
MECH_FAMILIES: list[tuple[str, tuple[str, ...]]] = [
    ("gates", ("gate-count",)),
    ("tribal", ("tribal", "tribe", "shared-creature-type", "warriors-matter")),
    ("party", ("party",)),
    ("sacrifice", ("sacrifice", "food", "bargain", "morbid",
                   "enchantment-hits-graveyard")),
    ("graveyard", ("graveyard", "self-mill", "undergrowth", "surveil")),
    ("counters", ("counter",)),
    ("auras_equipment", ("voltron", "aura", "equipment", "equipped", "modified")),
    ("artifacts", ("metalcraft", "artifact-count", "treasure")),
    ("lifegain", ("lifegain",)),
    ("energy", ("energy",)),
    ("cycling", ("cycling", "discard")),
    ("landfall", ("landfall",)),
    ("devotion", ("devotion",)),
    ("colorless", ("processor", "ingest", "colorless-creature", "devoid")),
    ("targeting", ("heroic", "valiant", "target your own", "targets it")),
    ("spells_matter", ("spells-matter", "magecraft", "prowess", "noncreature-spell",
                       "spectacle", "spells-in-graveyard", "instants")),
]


def mechanism_family(mech: str) -> str:
    m = mech.lower()
    return next((fam for fam, keys in MECH_FAMILIES if any(k in m for k in keys)), "other")


def _colours(book: CardBook, name: str) -> frozenset[str]:
    info = book.get(name)
    return frozenset() if info is None else info.colors


def usable_enablers(raw: dict, book: CardBook) -> list[str]:
    """The entry's enablers that resolve and are not lands."""
    return [nm for nm in raw["enablers"]
            if book.get(nm) is not None and not book.get(nm).is_land]


def drop_reasons(raw: dict, book: CardBook) -> list[str]:
    """Every reason the entry cannot be used, in check order; empty when it can."""
    reasons = [f"unresolvable {role} {nm!r}"
               for role, nm in [("payoff", raw["payoff"]), ("control", raw["control"]),
                                *(("enabler", nm) for nm in raw["enablers"])]
               if book.get(nm) is None]
    lands = [nm for nm in raw["enablers"] if book.get(nm) is not None and book.get(nm).is_land]
    if lands:
        reasons.append(f"land enablers {lands}")
    if not usable_enablers(raw, book):
        reasons.append("no usable enablers")
    return reasons


@dataclass(frozen=True)
class SynergyEntry:
    """One curated entry, resolved; ``idx`` is its place in the file."""

    idx: int
    set: str
    payoff: str
    control: str
    enablers: list[str]
    mechanism: str
    family: str
    strength: str
    payoff_colors: frozenset[str]
    control_colors: frozenset[str]
    enabler_q: float  # the usable enablers' mean label

    @classmethod
    def resolve(cls, idx: int, raw: dict, book: CardBook) -> SynergyEntry:
        enablers = usable_enablers(raw, book)
        return cls(
            idx=idx, set=raw["set"], payoff=raw["payoff"], control=raw["control"],
            enablers=enablers, mechanism=raw["mechanism"],
            family=mechanism_family(raw["mechanism"]), strength=raw["strength"],
            payoff_colors=_colours(book, raw["payoff"]),
            control_colors=_colours(book, raw["control"]),
            enabler_q=float(np.mean([book.get(n).qv for n in enablers]))
            if enablers else float("nan"),
        )

    @property
    def cards(self) -> set[str]:
        """The payoff, the control and every enabler."""
        return {self.payoff, self.control} | set(self.enablers)

    def dropped(self, reasons: list[str]) -> dict:
        """The record of a dropped entry: every reason, joined with ``"; "``."""
        return {"idx": self.idx, "set": self.set, "payoff": self.payoff,
                "mechanism": self.mechanism, "reason": "; ".join(reasons)}


def prepare_entries(raw: list[dict], book: CardBook) -> tuple[list[SynergyEntry], list[dict]]:
    """Resolve entries, drop the ones with LAND enablers (Guildgates).

    A dropped entry's ``reason`` names every reason it is dropped for, joined
    with ``"; "``."""
    entries, dropped = [], []
    for i, e in enumerate(raw):
        entry = SynergyEntry.resolve(i, e, book)
        reasons = drop_reasons(e, book)
        if reasons:
            dropped.append(entry.dropped(reasons))
        else:
            entries.append(entry)
    return entries, dropped


@dataclass(frozen=True)
class Mismatch:
    """Enablers borrowed from another entry, of another mechanism family."""

    enablers: list[str]
    family: str
    set: str
    source_payoff: str
    same_set: bool


def _mismatch_rank(e: SynergyEntry, o: SynergyEntry, kmax: int) -> tuple | None:
    """``o``'s sort key as ``e``'s mismatch donor (same set first, then the
    closest enabler quality), None when ``o`` cannot donate."""
    if o.family == e.family or len(o.enablers) < kmax:
        return None
    if e.cards & set(o.enablers[:kmax]):
        return None
    return o.set != e.set, abs(o.enabler_q - e.enabler_q), o.idx


def pick_mismatch(entries: list[SynergyEntry], i: int, kmax: int) -> Mismatch | None:
    """Enablers of another entry: different mechanism family, same count,
    same set if possible (else the closest-quality entry from another set)."""
    e = entries[i]
    ranked = [(rank, o) for o in entries if (rank := _mismatch_rank(e, o, kmax)) is not None]
    if not ranked:
        return None
    _, o = min(ranked, key=lambda c: c[0])
    return Mismatch(enablers=o.enablers[:kmax], family=o.family, set=o.set,
                    source_payoff=o.payoff, same_set=o.set == e.set)
