"""What every method of building a deck shares: which of a pool's cards have an
embedding, and the basic lands that complete the picked cards."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sealed.domain.manabase import compute_basic_lands
from sealed.infrastructure.card_files import ConvertedCards


def load_pool_embeddings(
    pool: Sequence[str], cards: ConvertedCards,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Load each pool card's embedding, dropping names with none.

    Returns ``(embeddings_by_name, valid_names)`` where ``valid_names`` is the
    subset of ``pool`` (in original order) that had an embedding on disk
    and ``embeddings_by_name`` maps each such name to its vector.
    """
    embeddings: dict[str, np.ndarray] = {}
    valid_names: list[str] = []
    for name in pool:
        emb = cards.embedding(name)
        if emb is not None:
            embeddings[name] = emb
            valid_names.append(name)
    return embeddings, valid_names


def assemble_full_deck(picked_cards: list[str], cards: ConvertedCards) -> list[str]:
    """Complete a deck's picked cards to 40 cards.

    Adds the basic-land manabase (``compute_basic_lands`` over the nonlands'
    mana costs) to the picked cards. Returns the picked cards followed by the
    basics, with duplicate cards repeated.
    """
    picked_texts = [
        text
        for name in picked_cards
        if (text := cards.text(name)) is not None
    ]
    lands = compute_basic_lands(picked_texts)
    full_deck: list[str] = list(picked_cards)
    for land_name, count in lands.items():
        full_deck.extend([land_name] * count)
    return full_deck
