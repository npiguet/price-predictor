"""``WinnabilityLabelTable``: the winnability labels of every card of a corpus."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from sealed.application.winnability_labels._counters import count_games
from sealed.application.winnability_labels._labels import (
    WinnabilityLabels,
    label_weights,
    shrunk_values,
    winnability_labels,
)
from sealed.application.winnability_labels._snapshot import write_snapshot
from sealed.domain.match import CardsPlayedRow
from sealed.infrastructure.card_files import ConvertedCards


class WinnabilityLabelTable:
    """The nine winnability labels of each card seen in a deck, by card name.

    Iterating gives the card names. ``shrinkage_k`` is how many neutral
    observations every label is shrunk with, and what its weight is counted
    against.
    """

    def __init__(self, labels: dict[str, WinnabilityLabels], shrinkage_k: float) -> None:
        self._labels = labels
        self._shrinkage_k = shrinkage_k

    @classmethod
    def from_games(
        cls, rows: Iterable[CardsPlayedRow], cards: ConvertedCards, shrinkage_k: float,
    ) -> WinnabilityLabelTable:
        """Count the games of ``rows`` in one pass. ``cards`` gives each card's
        colors; a card it has no text for is counted, and has none."""
        labels = {
            name: winnability_labels(name, counters, shrinkage_k)
            for name, counters in count_games(rows, cards).items()
        }
        return cls(labels, shrinkage_k)

    def drop_cards_without_text(self, cards: ConvertedCards) -> list[str]:
        """Drop the cards ``cards`` has no converted text for, and return their
        names, sorted."""
        missing = sorted(name for name in self._labels if name not in cards)
        for name in missing:
            del self._labels[name]
        return missing

    def shrunk(self, name: str) -> tuple[float | None, ...]:
        """The card's shrunk labels in the order of ``LABEL_NAMES``, None where
        the corpus holds no game the label is measured on."""
        return shrunk_values(self._labels[name])

    def weights(self, name: str) -> tuple[float, ...]:
        """How much each of the card's labels counts in training, in the order
        of ``LABEL_NAMES``: from 0 with no observation toward 1 with many."""
        return label_weights(self._labels[name].counters, self._shrinkage_k)

    def write_snapshot(self, path: Path) -> None:
        """Write the winnability-label file: every card's counts, raw and
        shrunk labels, for inspection and for the probes that read it."""
        write_snapshot(self._labels.values(), path)

    def __len__(self) -> int:
        return len(self._labels)

    def __iter__(self) -> Iterator[str]:
        return iter(self._labels)
