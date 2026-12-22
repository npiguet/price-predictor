"""The builder: a deck's nonland cards from deck search or a deck picker, then
its basic lands from the manabase heuristic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from sealed.application.deck_building._assembly import assemble_full_deck, load_pool_embeddings
from sealed.domain.deck_picker import DeckPicker, pick_walk
from sealed.domain.deck_scorer import DeckScorer
from sealed.domain.deck_search import NONLAND_DECK_SIZE, DeckSearch, DeckSearchSettings
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_picker


@dataclass(frozen=True)
class _EmbeddablePool:
    """A pool's cards that have an embedding, in pool order, copies repeated."""

    names: list[str]
    embeddings: dict[str, np.ndarray]

    @property
    def rows(self) -> list[np.ndarray]:
        return [self.embeddings[name] for name in self.names]


class _Method(Protocol):
    """How a builder chooses a deck's cards, basic lands aside."""

    def choose(self, pools: Sequence[_EmbeddablePool]) -> list[list[str]]:
        """The cards chosen from each of ``pools``, at least one."""
        ...

    def describe(self, label: str) -> str:
        """What a run's start line says after its pool count, ``label`` included."""
        ...


class Builder:
    """Builds one 40-card deck from each card pool it is given, by deck search
    (:meth:`searching`) or with a deck picker (:meth:`picking`)."""

    def __init__(self, method: _Method, cards: ConvertedCards) -> None:
        self._method = method
        self._cards = cards

    @classmethod
    def searching(
        cls, scorer: DeckScorer, cards: ConvertedCards,
        settings: DeckSearchSettings = DeckSearchSettings(),
    ) -> Builder:
        """A builder that searches for the deck ``scorer`` scores highest. The
        search draws from the global ``random``."""
        return cls(_Search(scorer, settings), cards)

    @classmethod
    def picking(cls, picker_checkpoint: Path, cards: ConvertedCards) -> Builder:
        """A builder that reads a deck off the ranking of the picker stored in
        ``picker_checkpoint``, run on the GPU when there is one."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        picker = load_picker(picker_checkpoint, device)
        return cls(_PickWalk(picker, device, _WidthCheck(picker_checkpoint, cards)), cards)

    def can_build(self, pool: Sequence[str]) -> bool:
        """Whether enough of the pool's cards have an embedding: 23, copies counted."""
        return self._embeddable(pool) is not None

    def build(self, pool: Sequence[str]) -> list[str] | None:
        """The deck built from ``pool``: its picked cards, then its basic
        lands; None when :meth:`can_build` refuses the pool.

        40 cards, unless the pool has 23 embeddable cards of which fewer than
        23 are nonland: a search then takes the whole pool.
        """
        return self.build_many([pool])[0]

    def build_many(self, pools: Sequence[Sequence[str]]) -> list[list[str] | None]:
        """:meth:`build` for each of ``pools``. A picker ranks them all in one
        forward pass, which agrees with one pass per pool to a rounding error."""
        embeddable = [self._embeddable(pool) for pool in pools]
        buildable = [pool for pool in embeddable if pool is not None]
        chosen = iter(self._method.choose(buildable) if buildable else [])
        return [
            None if pool is None else assemble_full_deck(next(chosen), self._cards)
            for pool in embeddable
        ]

    def _embeddable(self, pool: Sequence[str]) -> _EmbeddablePool | None:
        embeddings, names = load_pool_embeddings(pool, self._cards)
        if len(names) < NONLAND_DECK_SIZE:
            return None
        return _EmbeddablePool(names, embeddings)


def describe_method(builder: Builder, label: str) -> str:
    """How ``builder`` builds, for the start line of a run that labels its decks ``label``."""
    return builder._method.describe(label)


class _Search:
    """Deck search with a scorer, one pool after the other."""

    def __init__(self, scorer: DeckScorer, settings: DeckSearchSettings) -> None:
        self._scorer = scorer
        self._settings = settings

    def choose(self, pools: Sequence[_EmbeddablePool]) -> list[list[str]]:
        return [
            DeckSearch(self._scorer, pool.embeddings, self._settings).build(pool.names)
            for pool in pools
        ]

    def describe(self, label: str) -> str:
        settings = self._settings
        if settings.temperature > 0:
            return (
                f" with simulated annealing (label={label}, T0={settings.temperature}, "
                f"cooling={settings.cooling}, max_iter={settings.max_iterations}, "
                f"restarts={settings.restarts})"
            )
        return f" (label={label}, temperature 0, restarts={settings.restarts})"


@dataclass(frozen=True)
class _WidthCheck:
    """Refuses a picker trained on card embeddings of another width than the stored ones."""

    picker_checkpoint: Path
    cards: ConvertedCards

    def check(self, embedding_dim: int, stored_width: int) -> None:
        if embedding_dim != stored_width:
            raise ValueError(
                f"Picker checkpoint {self.picker_checkpoint} expects {embedding_dim}-wide card "
                f"embeddings, but stored card embeddings under {self.cards.embeddings_dir} are "
                f"{stored_width}-wide. Re-run `sealed encode-cards` with the "
                "encoder this picker was trained on."
            )


class _PickWalk:
    """One picker forward over the pools, zero-padded to the longest, then the
    pick walk over each pool's ranking."""

    def __init__(self, picker: DeckPicker, device: torch.device, width: _WidthCheck) -> None:
        self._picker = picker
        self._device = device
        self._width = width

    def choose(self, pools: Sequence[_EmbeddablePool]) -> list[list[str]]:
        rows = [pool.rows for pool in pools]
        self._width.check(self._picker.config.embedding_dim, rows[0][0].shape[0])
        logits = self._logits(rows)
        return [
            pick_walk(logits[i, : len(embeddings)], embeddings, pool.names)
            for i, (pool, embeddings) in enumerate(zip(pools, rows))
        ]

    def describe(self, label: str) -> str:
        return f" (label={label})"

    def _logits(self, rows: list[list[np.ndarray]]) -> torch.Tensor:
        longest = max(len(embeddings) for embeddings in rows)
        cards = np.zeros((len(rows), longest, rows[0][0].shape[0]), dtype=np.float32)
        mask = np.zeros((len(rows), longest), dtype=bool)
        for i, embeddings in enumerate(rows):
            cards[i, : len(embeddings)] = np.stack(embeddings)
            mask[i, : len(embeddings)] = True
        with torch.no_grad():
            logits, _ = self._picker(
                torch.from_numpy(cards).to(self._device), torch.from_numpy(mask).to(self._device),
            )
        return logits.cpu()
