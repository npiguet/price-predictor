"""The ``.npz`` card embedding files: one compressed array under the key
``embedding`` per card, written atomically, at the card's place in an embeddings
tree laid out like the cards tree."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from price_predictor.domain.card_text import ConvertedCardText

_KEY = "embedding"
_SUFFIX = ".npz"


def read_embedding(path: Path) -> np.ndarray:
    """The embedding a ``.npz`` file holds."""
    with np.load(path) as f:
        return f[_KEY].copy()


def write_embedding(path: Path, embedding: np.ndarray) -> None:
    """Write ``embedding`` to ``path`` atomically: data goes to a temp file
    (``{stem}.tmp.npz``) renamed onto ``path``, so a partial write is never
    visible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.stem + ".tmp" + _SUFFIX)
    np.savez_compressed(tmp, **{_KEY: embedding})
    os.replace(str(tmp), str(path))


def first_embedding_width(root: Path) -> int | None:
    """The width of the first readable embedding under ``root`` in sorted file
    order, or None without one. A truncated or foreign ``.npz`` is passed over."""
    for path in sorted(root.rglob("*" + _SUFFIX)):
        try:
            return int(read_embedding(path).shape[0])
        except Exception:
            continue
    return None


def delete_embeddings(root: Path) -> None:
    """Delete every embedding file under ``root``."""
    for path in root.rglob("*" + _SUFFIX):
        path.unlink()


@dataclass(frozen=True)
class EmbeddingSlot:
    """One converted card of a tree and the place of its embedding."""

    _text_path: Path
    _embedding_path: Path

    @property
    def label(self) -> str:
        """What names the card in a message: its converted file."""
        return str(self._text_path)

    @property
    def encoded(self) -> bool:
        """Whether the slot already holds an embedding."""
        return self._embedding_path.exists()

    def text(self) -> ConvertedCardText:
        """The card's converted text, read from its file."""
        return ConvertedCardText.from_file(self._text_path)

    def save(self, embedding: np.ndarray) -> None:
        """Write the card's embedding into the slot atomically (a partial
        write is never visible)."""
        write_embedding(self._embedding_path, embedding)


def embedding_slots(cards_path: Path, root: Path) -> Iterator[EmbeddingSlot]:
    """Every converted card's ``.txt`` under ``cards_path``, sorted, with the
    place its embedding has at the same position under ``root``."""
    for txt_path in sorted(cards_path.rglob("*.txt")):
        yield EmbeddingSlot(
            txt_path, (root / txt_path.relative_to(cards_path)).with_suffix(_SUFFIX),
        )
