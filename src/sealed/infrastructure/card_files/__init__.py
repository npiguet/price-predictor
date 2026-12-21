"""The converted-card trees on disk.

Hides how a card name becomes a file (sanitising, filename corrections, the
rebalanced spelling, the letter-keyed tree layout, the front-face and prefix
fallbacks), and the ``.npz`` card embedding files: their key, their
atomic write, their place in an embeddings tree laid out like the cards, and
that they sit beside the cards unless given a tree of their own. A caller asks
``ConvertedCards`` for a card's text, parsed card or embedding by name, and
``encode-cards`` fills the embedding slots it lists; no caller holds a path.
A run that reads many cards' embeddings holds them in a ``CardEmbeddingTable``:
each distinct card read once, as one row of a matrix.
"""

from sealed.infrastructure.card_files._cards import ConvertedCards
from sealed.infrastructure.card_files._table import CardEmbeddingTable

__all__ = ["CardEmbeddingTable", "ConvertedCards"]
