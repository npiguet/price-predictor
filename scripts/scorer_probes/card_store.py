"""The converted cards as the scorer probes read them, without the scorer.

``probe_lib`` loads torch to score decks. The label-level and figure scripts
(``label_probe``, ``make_text_pca``, ``make_figures``, the card sections of
``post_hoc_slices``) read only the converted cards, their embeddings and the
basic-land test, so they import this module instead and start without torch.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from _domain.card import Card
from _domain.card_features import card_classes

from sealed.domain import card_embedding_layout as layout
from sealed.domain.deck import BASIC_LAND_NAMES
from sealed.infrastructure.card_files import ConvertedCardLocator

FC = layout.FEATURE_COUNT


def is_basic(name: str) -> bool:
    return name.lower() in BASIC_LAND_NAMES


def nonbasic(deck: Iterable[str]) -> list[str]:
    return [c for c in deck if not is_basic(c)]


def det_block(embedding: np.ndarray) -> np.ndarray:
    """The embedding's trailing deterministic block."""
    return embedding[-FC:]


class CardStore:
    """The cards of one converted cards tree by name, each card's text and
    coloured pips read once."""

    def __init__(self, cards_path: Path):
        self.locator = ConvertedCardLocator(cards_path)
        self._cards: dict[str, Card | None] = {}
        self._pips: dict[str, np.ndarray | None] = {}

    def card(self, name: str) -> Card | None:
        """The card's converted text; None when the tree has no such card."""
        if name not in self._cards:
            text = self.locator.load_text(name)
            self._cards[name] = None if text is None else Card(text)
        return self._cards[name]

    def is_land(self, name: str) -> bool:
        card = self.card(name)
        return card is not None and card.is_land

    def embedded_card(self, name: str) -> Card | None:
        """The card with its embedding; None when either is missing."""
        text = self.locator.load_text(name)
        embedding = self.locator.load_embedding(name)
        if text is None or embedding is None:
            return None
        return Card(text, embedding)

    def pips(self, name: str) -> np.ndarray | None:
        """The coloured pip counts (W, U, B, R, G) of the card's deterministic
        block; None when it has no embedding."""
        if name not in self._pips:
            embedding = self.locator.load_embedding(name)
            self._pips[name] = (None if embedding is None
                                else det_block(embedding)[layout.COLOR_PIPS])
        return self._pips[name]

    def class_frame(self, names: pd.Series) -> pd.DataFrame:
        """``card_classes`` of each name, on ``names``' index; a name the tree
        lacks gets an empty card's classes."""
        return pd.DataFrame([card_classes(self.card(name) or Card.of("")) for name in names],
                            index=names.index)
