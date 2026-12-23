"""The start of a gen-1 training run: the corpus read into split, standardized
examples, the model with its optimizer and LR schedule, and the checkpoint paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import torch

from draft.application.train_draft_agent._examples import BatchSource, split_draft_disjoint
from draft.application.train_draft_agent._schedule import (
    _make_scheduler,
    _PlateauLR,
    _reapply_resume_lr,
)
from draft.application.train_draft_agent.imitation._examples import (
    DraftExample,
    _Loader,
    critic_standardization,
)
from draft.application.train_draft_agent.imitation._log import _log
from draft.application.train_draft_agent.imitation._loop import CheckpointTargets, Learner
from draft.application.train_draft_agent.imitation._model_setup import (
    CorpusShape,
    _Resume,
    _resume_or_build,
)
from draft.domain.agent_model import CriticScale
from draft.infrastructure.draft_agent_store import DraftAgentStore
from draft.infrastructure.draft_record_io import read_records
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.trainer_resume import recorded_config

if TYPE_CHECKING:
    from draft.application.train_draft_agent.imitation._run import TrainDraftAgentConfig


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
    _log(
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


def start_model(
    config: TrainDraftAgentConfig, store: DraftAgentStore, corpus: PreparedCorpus,
    device: torch.device,
) -> tuple[_Resume, BatchSource]:
    """The fresh, resumed or starting-checkpoint model, and what its batches are built
    from; a loaded checkpoint's stored standardization replaces the corpus's."""
    resume, stored_scale = _resume_or_build(config, store, corpus.shape)
    return resume, BatchSource(corpus.table, stored_scale or corpus.critic_scale, device)


def steps_per_epoch(config: TrainDraftAgentConfig, corpus: PreparedCorpus) -> int:
    return max(1, math.ceil(len(corpus.training_examples) / config.batch_size))


def build_learner(
    config: TrainDraftAgentConfig, resume: _Resume, n_steps: int, device: torch.device,
) -> Learner:
    """The model on ``device``, its optimizer (restored on ``--resume``) and its schedule."""
    model = resume.model.to(device)
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": config.lr}]
    )
    if resume.optimizer_state:
        optimizer.load_state_dict(resume.optimizer_state)
        # Re-apply config.lr (a possible --lr override) so the fresh scheduler
        # below recaptures its base_lr from it instead of the inherited one.
        _reapply_resume_lr(optimizer, config.lr)
    min_lr = config.min_lr if config.min_lr is not None else config.lr * 1e-3
    plateau = _PlateauLR(
        base_lr=config.lr, factor=config.lr_decay_factor,
        min_lr=min_lr, decay_count=resume.lr_decay_count,
    )
    # Warmup over a fraction of ONE epoch (not epochs*n_steps): with early
    # stopping a run rarely passes epoch ~2-3, so a warmup sized to the max
    # epoch count would never reach full LR.
    scheduler = _make_scheduler(optimizer, n_steps, config.warmup_frac, plateau)
    return Learner(model, optimizer, scheduler, plateau)


def checkpoint_targets(
    config: TrainDraftAgentConfig, store: DraftAgentStore,
) -> CheckpointTargets:
    """Create ``--checkpoint-dir``; ``latest.pt`` and this run's timestamped best there."""
    out_dir = config.checkpoint_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return CheckpointTargets(
        store, out_dir / "latest.pt", out_dir / f"{timestamp}.pt", recorded_config(config),
    )
