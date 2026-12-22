"""The ``train-scorer`` dataset: the match outcomes read into training
examples over one shared embedding table, their seeded train/validation
split, the two data loaders and the scorer's per-feature normalization
statistics."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from sealed.application.train_scorer._log import _log
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.corpus_files import iter_match_outcomes
from sealed.infrastructure.scorer_training_examples import (
    EmbeddingTable,
    build_training_examples,
    example_loader,
)

if TYPE_CHECKING:
    from sealed.application.train_scorer._run import TrainScorerConfig

#: Training examples as ``scorer_training_examples`` builds them: opaque here, split
#: and handed back to its loader and its feature statistics.
Examples = list[Any]


def _load_dataset(
    config: TrainScorerConfig, cards: ConvertedCards,
) -> tuple[Examples, Examples, EmbeddingTable]:
    """Load all outcomes, build a shared EmbeddingTable, and randomly split examples."""
    t0 = time.monotonic()
    outcomes = list(iter_match_outcomes(config.outcomes_path))
    _log(f"  parsed {len(outcomes)} match outcomes ({time.monotonic() - t0:.1f}s)")

    t1 = time.monotonic()
    examples, embedding_table = build_training_examples(outcomes, cards)
    _log(
        f"  built {len(examples)} training examples "
        f"(loaded card embeddings, {time.monotonic() - t1:.1f}s)",
    )
    if len(examples) < 2:
        return examples, [], embedding_table
    training_examples, validation_examples = train_test_split(
        examples,
        test_size=config.validation_fraction,
        random_state=config.random_seed,
        shuffle=True,
    )
    return training_examples, validation_examples, embedding_table


def _make_loaders(
    training_examples: Examples,
    validation_examples: Examples,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    return (
        example_loader(training_examples, batch_size, shuffle=True),
        example_loader(validation_examples, batch_size, shuffle=False),
    )


def _set_normalization_stats(
    model: DeckScorer,
    examples: Examples,
    embedding_table: EmbeddingTable,
) -> None:
    """Give the scorer the per-feature mean and std of the examples' cards'
    deterministic features; with no example it keeps its own."""
    if not examples:
        return
    mean, std = embedding_table.feature_stats(examples)
    model.feat_mean.copy_(mean)
    model.feat_std.copy_(std)
