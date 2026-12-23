"""The start of a gen-2 RL run: the corpora read into examples and learner
trajectories, the policy, critic and KL reference loaded and the corpus split, the
optimizer with its LR and coefficient schedules, and the checkpoint paths.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from draft.application.train_draft_agent._examples import BatchSource, split_draft_disjoint
from draft.application.train_draft_agent._schedule import (
    _make_scheduler,
    _PlateauLR,
    _reapply_resume_lr,
)
from draft.application.train_draft_agent.rl._coefficients import _CoefSchedule
from draft.application.train_draft_agent.rl._examples import (
    RLExample,
    _Loader,
)
from draft.application.train_draft_agent.rl._log import _log
from draft.application.train_draft_agent.rl._loop import RLCheckpointTargets, RLLearner
from draft.application.train_draft_agent.rl._loss import PolicyPair
from draft.application.train_draft_agent.rl._model_setup import _Resume, _resume_or_build
from draft.domain.draft_record import DraftRecord
from draft.infrastructure.draft_agent_store import DraftAgentStore
from draft.infrastructure.draft_record_io import read_records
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
    """The loaded checkpoint, the models on the device, what batches are built from
    (the reference's critic standardization), and the training set and the
    validation set, draft-disjoint."""

    resume: _Resume
    models: PolicyPair
    source: BatchSource
    training_examples: list[RLExample]
    validation_examples: list[RLExample]


def start_run(
    config: TrainDraftAgentRLConfig, store: DraftAgentStore, corpus: RLCorpus,
    device: torch.device,
) -> RLStart:
    """Load the models, split the corpus (refusing an empty training set) and log
    the run's shape."""
    resume = _resume_or_build(config, store, corpus.embedding_dim, corpus.embeddings_dir)
    scale = resume.critic_scale
    models = PolicyPair(resume.model.to(device), resume.reference.to(device))
    source = BatchSource(corpus.table, scale, device)
    training_ids, validation_ids = split_draft_disjoint(
        (ex.draft_index for ex in corpus.examples), config.validation_fraction,
    )
    training_examples = [ex for ex in corpus.examples if ex.draft_index in training_ids]
    validation_examples = [ex for ex in corpus.examples if ex.draft_index in validation_ids]
    if not training_examples:
        raise ValueError(
            "Empty training set; need more drafts or a smaller --validation-fraction"
        )
    _log(
        f"Examples: {len(training_examples)} training + "
        f"{len(validation_examples)} validation; "
        f"{len(corpus.trajectories)} learner trajectories "
        f"(embedding_dim={corpus.embedding_dim}, packs={corpus.max_packs}, "
        f"P={corpus.max_pack_size}); critic mean={scale.mean:.4f} std={scale.std:.4f}; "
        f"generation {resume.generation}; device {device}"
    )
    return RLStart(resume, models, source, training_examples, validation_examples)


def steps_per_epoch(config: TrainDraftAgentRLConfig, start: RLStart) -> int:
    return max(1, math.ceil(len(start.training_examples) / config.batch_size))


def build_learner(config: TrainDraftAgentRLConfig, start: RLStart, n_steps: int) -> RLLearner:
    """The optimizer (restored on ``--resume``), its LR schedule and plateau
    controller, and the entropy and KL coefficient schedules."""
    resume = start.resume
    model = start.models.model
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": config.lr}])
    if resume.optimizer_state:
        optimizer.load_state_dict(resume.optimizer_state)
        _reapply_resume_lr(optimizer, config.lr)
    min_lr = config.min_lr if config.min_lr is not None else config.lr * 1e-3
    plateau = _PlateauLR(
        base_lr=config.lr, factor=config.lr_decay_factor,
        min_lr=min_lr, decay_count=resume.lr_decay_count,
    )
    scheduler = _make_scheduler(optimizer, n_steps, config.warmup_frac, plateau)
    entropy_sched = _CoefSchedule(config.entropy_coef, config.entropy_decay_after)
    kl_sched = _CoefSchedule(config.kl_coef, config.entropy_decay_after)
    return RLLearner(start.models, optimizer, scheduler, plateau, entropy_sched, kl_sched)


def checkpoint_targets(
    config: TrainDraftAgentRLConfig, store: DraftAgentStore, generation: int,
) -> RLCheckpointTargets:
    """Create ``--checkpoint-dir``; ``latest.pt`` and this run's timestamped best there."""
    out_dir = config.checkpoint_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    training_config = {k: _recorded(v) for k, v in asdict(config).items()}
    return RLCheckpointTargets(
        store, out_dir / "latest.pt", out_dir / f"{timestamp}.pt", training_config, generation,
    )


def _recorded(value: Any) -> Any:
    """A config value as the checkpoint's ``training_config`` records it."""
    if isinstance(value, Path):
        return str(value)
    return list(value) if isinstance(value, tuple) else value
