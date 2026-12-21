"""The card embeddings a run reads, as the rows of one matrix."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sealed.infrastructure.card_files._cards import ConvertedCards

_LOAD_WORKERS = 8


class CardEmbeddingTable:
    """Each distinct card's embedding, read once and kept as one ``float32``
    row of a matrix: what a run holds in place of a copy of the embedding per
    example.

    A card gets the next row the first time it is asked for, so rows follow
    the order cards are asked in. A card without an embedding has no row:
    ``row`` answers None for it every time without reading again, and
    ``missing`` lists it.
    """

    def __init__(self, cards: ConvertedCards) -> None:
        self._cards = cards
        self._rows: list[np.ndarray] = []
        #: Every card asked for: its row, or None when it has no embedding.
        self._row_of: dict[str, int | None] = {}
        self._width: int | None = None

    def row(self, card_name: str) -> int | None:
        """The card's row, its embedding read on the first ask; None when it
        has none."""
        if card_name not in self._row_of:
            self._add(card_name, self._cards.embedding(card_name))
        return self._row_of[card_name]

    def load(self, card_names: Iterable[str]) -> None:
        """Read the embeddings of ``card_names`` ahead, several files at a
        time (NumPy releases the GIL while it decompresses one). The cards new
        to the table get their rows in the order given."""
        new = [name for name in dict.fromkeys(card_names) if name not in self._row_of]
        with ThreadPoolExecutor(max_workers=_LOAD_WORKERS) as executor:
            embeddings = list(executor.map(self._cards.embedding, new))
        for name, embedding in zip(new, embeddings, strict=True):
            self._add(name, embedding)

    def clear(self) -> None:
        """Forget every card, so the next one asked for gets row 0. The width
        stays known."""
        self._rows = []
        self._row_of = {}

    @property
    def names(self) -> tuple[str, ...]:
        """The card of each row: ``names[row]``."""
        return tuple(name for name, row in self._row_of.items() if row is not None)

    @property
    def missing(self) -> tuple[str, ...]:
        """The cards asked for that have no embedding, in the order first
        asked."""
        return tuple(name for name, row in self._row_of.items() if row is None)

    @property
    def width(self) -> int | None:
        """The width of a card embedding; None until one is read."""
        return self._width

    def matrix(self) -> np.ndarray:
        """The ``(rows, width)`` ``float32`` matrix; no rows, and width 1
        where none is known, before any card has one."""
        if not self._rows:
            return np.zeros((0, self._width or 1), dtype=np.float32)
        return np.stack(self._rows).astype(np.float32)

    def _add(self, card_name: str, embedding: np.ndarray | None) -> None:
        if embedding is None:
            self._row_of[card_name] = None
            return
        if self._width is None:
            self._width = int(embedding.shape[0])
        self._row_of[card_name] = len(self._rows)
        self._rows.append(np.asarray(embedding, dtype=np.float32))
