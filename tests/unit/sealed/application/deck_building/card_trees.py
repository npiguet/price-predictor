"""A small tree of converted cards with card embeddings, for the builder's tests."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from pathlib import Path

import numpy as np

from sealed.domain.card_embedding_layout import FEATURE_COUNT, IS_LAND
from sealed.infrastructure.card_files import ConvertedCards
from tests.unit.sealed.checkpoint_files import TINY_SCORER

#: The embedding width the tiny scorer reads.
WIDTH = TINY_SCORER.d_model


def card_tree(
    root: Path, names: Iterable[str], *, lands: Collection[str] = (), width: int = WIDTH,
) -> ConvertedCards:
    """The cards ``names`` under ``root``, each a random embedding of ``width``
    beside its text; those in ``lands`` are nonbasic lands, the others cost
    one green mana."""
    rng = np.random.default_rng(7)
    for name in names:
        is_land = name in lands
        folder = root / name[0]
        folder.mkdir(parents=True, exist_ok=True)
        cost = "types: land" if is_land else "mana cost: {G}\ntypes: creature"
        (folder / f"{name}.txt").write_text(f"name: {name}\n{cost}\n", encoding="utf-8")
        embedding = rng.standard_normal(width).astype(np.float32)
        embedding[width - FEATURE_COUNT + IS_LAND] = float(is_land)
        np.savez(folder / f"{name}.npz", embedding=embedding)
    return ConvertedCards(root)


def pool_of(prefix: str, size: int = 30) -> list[str]:
    """A pool of ``size`` different cards, ``<prefix>0``, ``<prefix>1``, ..."""
    return [f"{prefix}{i}" for i in range(size)]
