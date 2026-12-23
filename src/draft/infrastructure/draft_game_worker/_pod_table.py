"""The table of drafters a worker loads: one line per drafter, of five fields::

    draft_id;set_code;label;kind;cards

``kind`` is ``deck`` for a drafter that plays the deck the corpus records, or ``pool`` for
one whose deck Forge builds from its draft pool. ``cards`` is separated by ``|``; no Forge
card name contains ``;`` or ``|``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from draft.domain.draft_record import DraftGeometry, DraftRecord

#: The agent name whose drafters can be diverted, and the one they then play under.
_FORGE_DECISIONS = "forge-full"
_FORGE_THROUGHOUT = "forge-native"


@dataclass(frozen=True, slots=True)
class _Entry:
    draft_id: str
    set_code: str
    label: str
    kind: str
    cards: list[str]

    def line(self) -> str:
        return ";".join(
            (self.draft_id, self.set_code, self.label, self.kind, "|".join(self.cards)))


class PodTable:
    """The drafters of a corpus as the workers play them."""

    def __init__(self, entries: list[_Entry], native_fraction: float) -> None:
        self._entries = entries
        self._native_fraction = native_fraction

    @classmethod
    def of(
        cls, records: Iterable[DraftRecord], native_fraction: float = 0.0,
        rng: random.Random | None = None,
    ) -> PodTable:
        """Every drafter with its recorded deck, except that each ``forge-full`` one is,
        with probability ``native_fraction``, ``forge-native`` instead: Forge builds its
        deck from its pool. The draw is made here, once per drafter, so a drafter is
        diverted in all of its matches or in none."""
        draw = (rng or random).random
        return cls([
            entry for record in records for entry in _entries_of(record, native_fraction, draw)
        ], native_fraction)

    @property
    def drafters(self) -> int:
        return len(self._entries)

    @property
    def labels(self) -> list[str]:
        """The agent names the drafters play under, sorted."""
        return sorted({entry.label for entry in self._entries})

    def can_pair(self, include_mirrors: bool) -> bool:
        """Whether some pod has two drafters a worker may pair, of different names unless
        ``include_mirrors``. The worker applies the same rule (``PodTableIndex.java``)."""
        pods: dict[str, list[str]] = defaultdict(list)
        for entry in self._entries:
            pods[entry.draft_id].append(entry.label)
        return any(
            len(labels if include_mirrors else set(labels)) > 1 for labels in pods.values())

    def diverted_line(self) -> str | None:
        """How many drafters Forge builds the deck of, or ``None`` when none was to be."""
        if self._native_fraction == 0:
            return None
        labels = [entry.label for entry in self._entries]
        diverted = labels.count(_FORGE_THROUGHOUT)
        return (
            f"Forge-native: {diverted} of {diverted + labels.count(_FORGE_DECISIONS)} "
            f"{_FORGE_DECISIONS} drafters diverted to {_FORGE_THROUGHOUT}"
        )

    def write(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as out:
            out.writelines(f"{entry.line()}\n" for entry in self._entries)


def _entries_of(record: DraftRecord, native_fraction: float, draw) -> Iterable[_Entry]:
    set_code = record.boosters[0].set_code  # the same on every booster of a pod
    for seat, drafter in enumerate(record.drafters):
        if drafter.agent == _FORGE_DECISIONS and draw() < native_fraction:
            pool = DraftGeometry.from_record(record).draft_pool(record, seat)
            yield _Entry(record.draft_id, set_code, _FORGE_THROUGHOUT, "pool", pool)
        else:
            yield _Entry(record.draft_id, set_code, drafter.agent, "deck", drafter.deck)
