"""The ``.npz`` card embedding files: one compressed array under the key
``embedding`` per card, written atomically, at the card's place in an embeddings
tree laid out like the cards tree."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np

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


def delete_embeddings(root: Path) -> None:
    """Delete every embedding file under ``root``."""
    for path in root.rglob("*" + _SUFFIX):
        path.unlink()


def embedding_slots(cards_path: Path, root: Path) -> Iterator[tuple[Path, Path]]:
    """Every converted card's ``.txt`` under ``cards_path``, sorted, with the path
    its embedding has at the same place under ``root``."""
    for txt_path in sorted(cards_path.rglob("*.txt")):
        yield txt_path, (root / txt_path.relative_to(cards_path)).with_suffix(_SUFFIX)
