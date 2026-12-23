"""The start of a gen-2 RL run: the corpora read into examples and learner
trajectories, the policy, critic and KL reference, the corpus split, and the optimizer
with its learning rate and coefficient schedules.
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
from draft.application.train_draft_agent.rl._coefficients import _CoefSchedule
from draft.application.train_draft_agent.rl._examples import (
    RLExample,
    _Loader,
)
from draft.application.train_draft_agent.rl._loop import RLLearner, RLTrainingData
from draft.application.train_draft_agent.rl._loss import PolicyPair
from draft.domain.agent_model import CriticScale
from draft.domain.draft_record import DraftRecord
from draft.infrastructure.agent_checkpoints import load_checkpoint
from draft.infrastructure.drafts_corpus import read_records
from sealed.infrastructure.card_files import ConvertedCards

if TYPE_CHECKING:
    from draft.application.train_draft_agent.rl._run import TrainDraftAgentRLConfig


@dataclass(frozen=True)
class RLCorpus:
    """Every example of the corpora, the on-policy learner drafters' trajectories, the
    shared embedding table and the shape the loader saw."""

    examples: list[RLExample]
    trajectories: list[list[RLExample]]
    table: np.ndarray
    embedding_dim: int
    max_packs: int
    max_pack_size: int
    #: Where the stored card embeddings were read, for a message.
    embeddings_dir: Path


def load_corpus(config: TrainDraftAgentRLConfig) -> RLCorpus:
    """Read and convert the corpora; refuse one with nothing for the learner."""
    on_policy, critic_only = _read_corpora(config)
    locator = ConvertedCards(
        config.cards_path, card_embeddings_path=config.card_embeddings_path,
    )
    loader = _Loader(locator, set(config.learner_agents))
    examples, trajectories = loader.build(on_policy, critic_only)
    embedding_dim = _usable_width(config, loader, examples, trajectories)
    return RLCorpus(
        examples, trajectories, loader.table(), embedding_dim,
        loader.max_packs, loader.max_pack_size, locator.embeddings_dir,
    )


def _read_corpora(
    config: TrainDraftAgentRLConfig,
) -> tuple[list[DraftRecord], list[DraftRecord]]:
    """The on-policy records (refused when there are none) and the critic-only ones."""
    on_policy = list(read_records(config.drafts_path))
    if not on_policy:
        raise ValueError(f"No records in {config.drafts_path}")
    critic_only: list[DraftRecord] = []
    for path in config.critic_corpus:
        critic_only.extend(read_records(path))
    return on_policy, critic_only


def _usable_width(
    config: TrainDraftAgentRLConfig, loader: _Loader, examples: list[RLExample],
    trajectories: list[list[RLExample]],
) -> int:
    """The cache's embedding width, once the corpus is known to have examples and
    learner trajectories."""
    if not examples:
        raise ValueError("No usable training examples (all picks missing embeddings?)")
    embedding_dim = loader.embedding_dim
    if embedding_dim is None:
        raise ValueError("Could not determine embedding dimension from the cache")
    if not trajectories:
        raise ValueError(
            "No learner trajectories — does --drafts-path contain drafters with a "
            f"--learner-agents label ({', '.join(sorted(config.learner_agents))})?"
        )
    return embedding_dim


@dataclass(frozen=True)
class RLStart:
    """The policy and critic a run trains beside their frozen KL reference, both on the
    device, the critic standardization they were trained with, their training generation,
    and where the run starts: from zero, or where the ``--resume`` checkpoint left off."""

    models: PolicyPair
    critic_scale: CriticScale
    generation: int
    progress: TrainingProgress = field(default_factory=TrainingProgress)
    #: The resumed optimizer's; None starts a fresh one.
    optimizer_state: dict[str, Any] | None = None
    decays_taken: int = 0


def start_models(
    config: TrainDraftAgentRLConfig, corpus: RLCorpus, device: torch.device,
) -> RLStart:
    """Load policy and critic from ``--checkpoint`` or ``--resume``.

    The KL reference is a frozen copy of the weights the run starts from: the reference
    πₖ, or the resumed-from weights (research D7).
    """
    path = config.resume if config.resume is not None else config.checkpoint
    assert path is not None  # the config was validated: exactly one is given
    checkpoint = load_checkpoint(path)
    require_embedding_width(checkpoint.config, corpus.embedding_dim, corpus.embeddings_dir)
    # Built in this order: each build draws from the torch RNG.
    models = PolicyPair(checkpoint.model.to(device), checkpoint.frozen_copy().to(device))
    if config.resume is None:
        return RLStart(models, checkpoint.critic_scale, checkpoint.generation + 1)
    return RLStart(
        models, checkpoint.critic_scale,
        # The same run goes on, so it keeps its generation; an imitation checkpoint
        # resumed here becomes the first RL one.
        max(2, checkpoint.generation),
        TrainingProgress(checkpoint.next_epoch, checkpoint.best_validation_loss),
        checkpoint.optimizer_state, inherited_decays(checkpoint, config.lr),
    )


def split_corpus(
    config: TrainDraftAgentRLConfig, corpus: RLCorpus, start: RLStart, device: torch.device,
) -> RLTrainingData:
    """Split the corpus draft-disjoint (refusing an empty training set) and log the run's
    shape."""
    training_ids, validation_ids = split_draft_disjoint(
        (ex.draft_index for ex in corpus.examples), config.validation_fraction,
    )
    training_examples = [ex for ex in corpus.examples if ex.draft_index in training_ids]
    validation_examples = [ex for ex in corpus.examples if ex.draft_index in validation_ids]
    if not training_examples:
        raise ValueError(
            "Empty training set; need more drafts or a smaller --validation-fraction"
        )
    scale = start.critic_scale
    log(
        f"Examples: {len(training_examples)} training + "
        f"{len(validation_examples)} validation; "
        f"{len(corpus.trajectories)} learner trajectories "
        f"(embedding_dim={corpus.embedding_dim}, packs={corpus.max_packs}, "
        f"P={corpus.max_pack_size}); critic mean={scale.mean:.4f} std={scale.std:.4f}; "
        f"generation {start.generation}; device {device}"
    )
    return RLTrainingData(
        training_examples,
        # Sorted by length, so the batches of an eval need little padding.
        sorted(validation_examples, key=lambda ex: ex.n_tokens),
        corpus.trajectories, BatchSource(corpus.table, scale, device),
        n_steps=math.ceil(len(training_examples) / config.batch_size),
    )


def build_learner(config: TrainDraftAgentRLConfig, start: RLStart, n_steps: int) -> RLLearner:
    """The optimizer (restored on ``--resume``), its learning rate, and the entropy and KL
    coefficient schedules."""
    model = start.models.model
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": config.lr}])
    if start.optimizer_state is not None:
        optimizer.load_state_dict(start.optimizer_state)
    rate = LearningRate(
        optimizer, config, warmup_steps=n_steps * config.warmup_frac,
        decays_taken=start.decays_taken,
    )
    entropy_sched = _CoefSchedule(config.entropy_coef, config.entropy_decay_after)
    kl_sched = _CoefSchedule(config.kl_coef, config.entropy_decay_after)
    return RLLearner(start.models, optimizer, rate, entropy_sched, kl_sched, start.generation)
