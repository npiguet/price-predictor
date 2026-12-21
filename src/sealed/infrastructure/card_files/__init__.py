"""The converted-card trees on disk.

Hides how a card name becomes a file (sanitising, filename corrections, the
rebalanced spelling, the letter-keyed and flat tree layouts, the front-face and
prefix fallbacks), and the ``.npz`` card embedding files: their key, their
atomic write and their place in an embeddings tree laid out like the cards.
"""

from sealed.infrastructure.card_files._locator import ConvertedCardLocator

__all__ = ["ConvertedCardLocator"]
