"""A deck scorer's training run, from its config to its result."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sealed.application.train_scorer._checkpoints import EpochAccuracy, _persist_checkpoint
from sealed.application.train_scorer._log import _log
from sealed.application.train_scorer._training_loop import (
    TrainingMetrics,
    _PeakPatience,
    _print_epoch_report,
    _train_one_epoch,
    _validate_epoch,
)
from sealed.application.train_scorer._training_setup import _prepare
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.scorer_training_examples import EmbeddingTable


@dataclass
class TrainScorerConfig:
    outcomes_path: Path
    cards_path: Path
    checkpoint_dir: Path
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None
    resume: Path | None = None
    scorer_checkpoint: Path | None = None
    #: Where a fresh Phase B run takes its encoder weights; None on Phase A.
    encoder_checkpoint: Path | None = None
    #: The vocabulary the card encoder was trained with; None on Phase A.
    vocab_path: Path | None = None
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-5
    n_layers: int = 6
    n_heads: int = 4
    n_seeds: int = 4
    d_ff: int = 1088
    mlp_hidden: int = 256
    dropout: float = 0.2
    card_encoder_lr: float = 0.0
    patience: int = 5
    validation_fraction: float = 0.2
    random_seed: int = 42
    encoder_chunk_size: int = 128
    max_grad_norm: float = 100.0
    margin_weighting: str = "none"  # "none" | "linear" | "log"

    @property
    def phase(self) -> Literal["A", "B"]:
        return "A" if self.card_encoder_lr == 0 else "B"

    def scorer_config(self, d_model: int) -> ScorerConfig:
        """Build the architecture config for a fresh scorer.

        ``d_model`` is the width of the stored card embeddings (encoder
        pooled card vector width + ``FEATURE_COUNT``), read off the loaded ``.npz``
        files by the caller — it is not a user-chosen knob.
        """
        return ScorerConfig(
            d_model=d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            n_seeds=self.n_seeds,
            d_ff=self.d_ff,
            mlp_hidden=self.mlp_hidden,
            dropout=self.dropout,
        )


@dataclass
class TrainScorerResult:
    model: DeckScorer
    metrics: TrainingMetrics
    embedding_table: EmbeddingTable


def train_scorer(config: TrainScorerConfig) -> TrainScorerResult:
    """Train the deck scorer on the match-outcomes corpus, writing its
    checkpoints to ``config.checkpoint_dir``."""
    ctx = _prepare(config)

    metrics = TrainingMetrics()
    best_scorer_accuracy = ctx.best_scorer_accuracy
    patience = _PeakPatience(config.patience)

    _log(f"Starting training loop ({config.epochs} epochs)")
    for epoch in range(ctx.start_epoch, ctx.start_epoch + config.epochs):
        train_stats = _train_one_epoch(ctx)
        metrics.training_losses.append(train_stats.loss)

        validation = _validate_epoch(ctx, metrics)
        _print_epoch_report(epoch, train_stats, validation, metrics)
        new_best, best_scorer_accuracy = _persist_checkpoint(
            ctx, EpochAccuracy(epoch, validation.accuracy, best_scorer_accuracy),
        )
        if patience.exhausted(new_best):
            break

    return TrainScorerResult(
        model=ctx.model,
        metrics=metrics,
        embedding_table=ctx.embedding_table,
    )
