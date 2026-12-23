"""The start of a gen-1 training run: the corpus read into split, standardized
examples, the model, and the optimizer and learning rate that step it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from draft.application.progress_log import log
from draft.application.train_draft_agent._examples import (
    BatchSource,
    require_embedding_width,
    split_draft_disjoint,
)
from draft.application.train_draft_agent._schedule import (
    LearningRate,
    TrainingProgress,
    inherited_decays,
)
from draft.application.train_draft_agent.imitation._examples import (
    DraftExample,
    _Loader,
    critic_standardization,
)
from draft.application.train_draft_agent.imitation._loop import Learner, TrainingData
from draft.domain.agent_model import CriticScale, DraftAgentConfig, DraftAgentModel
from draft.infrastructure.agent_checkpoints import AgentCheckpoint, load_checkpoint
from draft.infrastructure.drafts_corpus import read_records
from sealed.infrastructure.card_files import ConvertedCards

if TYPE_CHECKING:
    from draft.application.train_draft_agent.imitation._run import TrainDraftAgentConfig


@dataclass(frozen=True)
class CorpusShape:
    """What a fresh model is sized from, and a loaded one checked against: the
    cache's embedding width and the corpus's packs and pack size, with the
    directory the stored embeddings were read under (for a message)."""

    embedding_dim: int
    packs: int
    pack_size: int
    embeddings_dir: Path


@dataclass(frozen=True)
class PreparedCorpus:
    """The corpus's examples split draft-disjoint, the shared embedding table, the
    shape a model is sized from, and the training set's critic standardization."""

    training_examples: list[DraftExample]
    validation_examples: list[DraftExample]
    table: np.ndarray
    shape: CorpusShape
    critic_scale: CriticScale


def load_corpus(config: TrainDraftAgentConfig) -> PreparedCorpus:
    """Read, convert, split and standardize the corpus; refuse one with nothing to train on."""
    cards = ConvertedCards(config.cards_path, card_embeddings_path=config.card_embeddings_path)
    loader, examples = _convert_records(config, cards)
    table = loader.table()  # shared (num_unique_cards, dim) embedding table
    training_ids, validation_ids = split_draft_disjoint(
        (ex.draft_index for ex in examples), config.validation_fraction,
    )
    training_examples = [ex for ex in examples if ex.draft_index in training_ids]
    validation_examples = [ex for ex in examples if ex.draft_index in validation_ids]
    if not training_examples:
        raise ValueError(
            "Empty training set; need more drafts or a smaller --validation-fraction"
        )
    scale = critic_standardization(training_examples)
    log(
        f"Examples: {len(training_examples)} training + "
        f"{len(validation_examples)} validation "
        f"(embedding_dim={loader.embedding_dim}, packs={loader.max_packs}, "
        f"P={loader.max_pack_size}); critic mean={scale.mean:.4f} std={scale.std:.4f}"
    )
    shape = CorpusShape(
        loader.embedding_dim, loader.max_packs, loader.max_pack_size, cards.embeddings_dir,
    )
    return PreparedCorpus(training_examples, validation_examples, table, shape, scale)


def _convert_records(
    config: TrainDraftAgentConfig, cards: ConvertedCards,
) -> tuple[_Loader, list[DraftExample]]:
    """The corpus's examples and the loader that built them over ``cards``.

    The parsed records (~1 GB of JSON on a big corpus) are freed on return,
    once the examples are built.
    """
    records = list(read_records(config.drafts_path))
    if not records:
        raise ValueError(f"No records in {config.drafts_path}")

    loader = _Loader(cards, set(config.imitation_agents))
    examples = loader.build(records)
    if not examples:
        raise ValueError("No usable training examples (all picks missing embeddings?)")
    if loader.embedding_dim is None:
        raise ValueError("Could not determine embedding dimension from the cache")
    return loader, examples


@dataclass(frozen=True)
class ModelStart:
    """The model a run trains, its critic standardization, and where the run starts: from
    zero, or where the ``--resume`` checkpoint left off."""

    model: DraftAgentModel
    critic_scale: CriticScale
    progress: TrainingProgress = field(default_factory=TrainingProgress)
    #: The resumed optimizer's; None starts a fresh one.
    optimizer_state: dict[str, Any] | None = None
    decays_taken: int = 0


def start_model(config: TrainDraftAgentConfig, corpus: PreparedCorpus) -> ModelStart:
    """The resumed, starting-checkpoint or fresh model. A loaded checkpoint's stored critic
    standardization replaces the corpus's."""
    if config.resume is not None:
        return _resumed(_load_checked(config.resume, corpus.shape), config.lr)
    if config.checkpoint is not None:
        checkpoint = _load_checked(config.checkpoint, corpus.shape)
        return ModelStart(checkpoint.model, checkpoint.critic_scale)
    return ModelStart(_fresh_model(config, corpus.shape), corpus.critic_scale)


def _load_checked(path: Path, shape: CorpusShape) -> AgentCheckpoint:
    """The checkpoint at ``path``, refused when it was trained on other card embeddings."""
    checkpoint = load_checkpoint(path)
    require_embedding_width(checkpoint.config, shape.embedding_dim, shape.embeddings_dir)
    return checkpoint


def _resumed(checkpoint: AgentCheckpoint, lr: float) -> ModelStart:
    return ModelStart(
        checkpoint.model, checkpoint.critic_scale,
        TrainingProgress(checkpoint.next_epoch, checkpoint.best_validation_loss),
        checkpoint.optimizer_state, inherited_decays(checkpoint, lr),
    )


def _fresh_model(config: TrainDraftAgentConfig, shape: CorpusShape) -> DraftAgentModel:
    return DraftAgentModel(DraftAgentConfig(
        embedding_dim=shape.embedding_dim,
        packs=shape.packs,
        P=shape.pack_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        ff_dim=config.ff_dim,
        dropout=config.dropout,
    ))


def training_data(
    config: TrainDraftAgentConfig, corpus: PreparedCorpus, critic_scale: CriticScale,
    device: torch.device,
) -> TrainingData:
    """What the loop trains and validates on, its batches standardized by ``critic_scale``."""
    return TrainingData(
        corpus.training_examples,
        # Sorted by length, so the batches of an eval need little padding.
        sorted(corpus.validation_examples, key=lambda ex: ex.n_tokens),
        BatchSource(corpus.table, critic_scale, device),
        n_steps=math.ceil(len(corpus.training_examples) / config.batch_size),
    )


def build_learner(
    config: TrainDraftAgentConfig, start: ModelStart, n_steps: int, device: torch.device,
) -> Learner:
    """The model on ``device``, its optimizer (restored on ``--resume``) and its learning
    rate.

    The warmup is a fraction of ONE epoch: with early stopping a run rarely passes epoch
    2 or 3, so one sized to ``--epochs`` would never reach the full rate.
    """
    model = start.model.to(device)
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": config.lr}])
    if start.optimizer_state is not None:
        optimizer.load_state_dict(start.optimizer_state)
    rate = LearningRate(
        optimizer, config, warmup_steps=n_steps * config.warmup_frac,
        decays_taken=start.decays_taken,
    )
    return Learner(model, optimizer, rate)
