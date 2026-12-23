"""The deck and the deck score of every drafter of a pod."""

from __future__ import annotations

from pathlib import Path

from run_files.torch_training import select_device
from sealed.application.deck_building import Builder, score_decks
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_scorer


def deck_labeler(
    scorer_checkpoint: Path, build_method: str, cards: ConvertedCards,
    picker_checkpoint: Path | None = None,
) -> DeckLabeler:
    """Decks built by ``build_method``, ``"picker"`` (which needs ``picker_checkpoint``)
    or ``"search"``, and scored by the deck scorer."""
    scorer = load_scorer(scorer_checkpoint, select_device())
    if build_method == "search":
        builder = Builder.searching(scorer, cards)
    else:
        builder = Builder.picking(picker_checkpoint, cards)
    return DeckLabeler(builder, scorer, cards)


class DeckLabeler:
    """Builds each pool's deck with ``builder`` and scores it with ``scorer``."""

    def __init__(self, builder: Builder, scorer, cards: ConvertedCards) -> None:
        self._builder = builder
        self._scorer = scorer
        self._cards = cards

    def label(self, pools: list[list[str]]) -> list[tuple[list[str], float | None]]:
        """Each pool's deck and deck score, the decks scored in one forward pass. A pool
        no deck can be built from (< 23 embeddable cards) gives ``([], None)``."""
        decks = self._builder.build_many(pools)
        built = [deck for deck in decks if deck is not None]
        scores = iter(score_decks(self._scorer, built, self._cards))
        return [([], None) if deck is None else (deck, float(next(scores))) for deck in decks]
