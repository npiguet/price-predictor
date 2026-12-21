"""A ``train-scorer`` run's setup: the dataset, the scorer it starts from,
the normalization statistics, the device, the Phase B encoder, the
optimizer and the loaders, gathered into the run's training context."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from price_predictor.domain.tokenizer import MtgTokenizer
from sealed.application.scorer_checkpoints import _build_training_config
from sealed.application.scorer_dataset import (
    _load_dataset,
    _make_loaders,
    _set_normalization_stats,
)
from sealed.application.scorer_encoder_loading import (
    _build_phase_b_encoder,
    _check_encoder_width,
)
from sealed.application.scorer_log import _log
from sealed.application.scorer_resume import (
    ResumeState,
    _build_optimizer,
    _move_optimizer_state,
    _resume_or_build_model,
)
from sealed.application.scorer_training_context import _TrainingContext
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import ScorerStore
from sealed.infrastructure.scorer_examples import EmbeddingTable

if TYPE_CHECKING:
    from sealed.application.train_scorer import TrainScorerConfig


@dataclass(frozen=True)
class PhaseBEncoder:
    """What Phase B adds to a run: the encoder it fine-tunes, the tokenizer
    and sequence length its cards are encoded with, the locator their
    converted text is read through and each table row's card name. Every
    field is None on a Phase A run."""

    encoder: torch.nn.Module | None = None
    tokenizer: MtgTokenizer | None = None
    max_seq_len: int | None = None
    locator: ConvertedCards | None = None
    idx_to_name: dict[int, str] | None = None


def _log_scorer_source(config: TrainScorerConfig, resume: ResumeState) -> None:
    """Log what the run's scorer starts from: a resume, a starting checkpoint or a fresh build."""
    if config.resume is not None:
        _log(f"Resumed from checkpoint at epoch {resume.start_epoch}")
    elif config.scorer_checkpoint is not None:
        _log(f"Scorer starts from checkpoint {config.scorer_checkpoint}")
    else:
        _log(
            f"Built fresh scorer model (d_model={resume.model.config.d_model}, "
            f"n_layers={config.n_layers}, dropout={config.dropout})"
        )


@dataclass(frozen=True)
class _StoredCards:
    """The run's converted cards and the table of their stored embeddings."""

    cards: ConvertedCards
    table: EmbeddingTable


def _load_phase_b_encoder(
    config: TrainScorerConfig,
    resume: ResumeState,
    stored: _StoredCards,
    device: torch.device,
) -> PhaseBEncoder:
    """The run's Phase B encoder, checked against the stored card embeddings'
    pooled-vector width and moved to ``device``; an empty one on a Phase A run."""
    if config.phase != "B":
        return PhaseBEncoder()
    encoder, tokenizer, max_seq_len = _build_phase_b_encoder(config, resume)
    _check_encoder_width(encoder, stored.table.embedding_dim, stored.cards.embeddings_dir)
    encoder.to(device)
    locator = stored.cards
    idx_to_name = {
        idx: name for name, idx in stored.table.name_to_idx.items()
    }
    _log(
        f"Phase B encoder loaded (d_model={encoder.config.d_model}, "  # type: ignore[attr-defined]
        f"max_seq_len={max_seq_len}); {len(idx_to_name)} cards available "
        "for tokenization"
    )
    return PhaseBEncoder(encoder, tokenizer, max_seq_len, locator, idx_to_name)


def _restored_optimizer(
    config: TrainScorerConfig,
    resume: ResumeState,
    encoder: torch.nn.Module | None,
    device: torch.device,
) -> torch.optim.Optimizer:
    """The run's optimizer, with a resumed checkpoint's state moved to ``device``."""
    optimizer = _build_optimizer(resume.model, config, encoder=encoder)
    if resume.optimizer_state:
        optimizer.load_state_dict(resume.optimizer_state)
        _move_optimizer_state(optimizer, device)
    return optimizer


def _prepare(
    config: TrainScorerConfig, store: ScorerStore,
) -> _TrainingContext:
    t0 = time.monotonic()
    _log(f"Loading dataset from {config.outcomes_path}")
    cards = ConvertedCards(
        config.cards_path, card_embeddings_path=config.card_embeddings_path,
    )
    training_examples, validation_examples, embedding_table = _load_dataset(config, cards)
    _log(
        f"Dataset ready: {len(training_examples)} training + {len(validation_examples)} validation "
        f"examples, {embedding_table.num_cards} unique cards "
        f"({time.monotonic() - t0:.1f}s)",
    )

    resume = _resume_or_build_model(
        config, store, embedding_table.embedding_dim, cards.embeddings_dir,
    )
    _log_scorer_source(config, resume)

    _log("Computing per-card feature normalization stats")
    _set_normalization_stats(resume.model, training_examples, embedding_table)

    device = _select_device()
    resume.model.to(device)
    embedding_table.to(device)

    phase_b = _load_phase_b_encoder(
        config, resume, _StoredCards(cards, embedding_table), device,
    )
    _log(f"Model and embedding table moved to {device}")

    optimizer = _restored_optimizer(config, resume, phase_b.encoder, device)

    training_loader, validation_loader = _make_loaders(
        training_examples, validation_examples, config.batch_size,
    )

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_config = _build_training_config(config)
    _log(
        f"Setup complete in {time.monotonic() - t0:.1f}s "
        f"(batch_size={config.batch_size}, "
        f"~{len(training_examples) // max(config.batch_size, 1)} training batches/epoch)",
    )

    return _TrainingContext(
        model=resume.model,
        optimizer=optimizer,
        embedding_table=embedding_table,
        training_loader=training_loader,
        validation_loader=validation_loader,
        latest_path=config.checkpoint_dir / config.latest_checkpoint_name(),
        best_path=config.checkpoint_dir / config.best_checkpoint_name(),
        start_epoch=resume.start_epoch,
        best_scorer_accuracy=resume.best_scorer_accuracy,
        device=device,
        training_config=training_config,
        encoder=phase_b.encoder,
        tokenizer=phase_b.tokenizer,
        card_token_cache={} if phase_b.encoder is not None else None,
        locator=phase_b.locator,
        idx_to_name=phase_b.idx_to_name,
        reference_batch=None,
        max_seq_len=phase_b.max_seq_len,
        encoder_chunk_size=config.encoder_chunk_size,
        max_grad_norm=config.max_grad_norm,
        margin_weighting=config.margin_weighting,
    )


def _select_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Deck scorer training on device: {device}")
    return device
