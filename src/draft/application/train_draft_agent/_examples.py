"""What sits between a drafts corpus and a minibatch and that the imitation (gen-1),
offline-RL (gen-2) and online GRPO (gen-3) trainers all need identically.

Every trainer has its own example class, which holds a pick's
:class:`~draft.domain.pick_state.RawPickState` beside what that trainer learns
from it. ``length_bucketed_batches`` only requires an ``n_tokens`` attribute of it.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

import numpy as np
import torch

from draft.domain.agent_model import CriticScale, DraftAgentConfig

#: Hardcoded (FR-035): governs init, the shuffles and the draft-disjoint split.
RANDOM_SEED = 42

_MISSING_SAMPLE_SIZE = 20


def missing_cards_sample(missing: Sequence[str]) -> str:
    """The cards a loader names in its log line out of all those it dropped for
    having no embedding: the first ones it met, sorted."""
    return ", ".join(sorted(missing[:_MISSING_SAMPLE_SIZE]))


class _HasTokenCount(Protocol):
    @property
    def n_tokens(self) -> int: ...


E = TypeVar("E", bound=_HasTokenCount)

_BUCKET_MULTIPLIER = 50  # megabatch = bucket_multiplier * batch_size examples


def length_bucketed_batches(
    examples: list[E], batch_size: int, rng: random.Random,
) -> list[list[E]]:
    """Group similar-length examples into batches; reshuffle batch order per call.

    Examples are shuffled, partitioned into megabatches, sorted by token count
    *within* each megabatch, cut into batches, and the batch order is shuffled.
    So each batch holds near-equal-length examples (little padding wasted on
    masks) while still varying composition and order across epochs.
    """
    order = list(examples)
    rng.shuffle(order)
    mega = batch_size * _BUCKET_MULTIPLIER
    batches: list[list[E]] = []
    for start in range(0, len(order), mega):
        chunk = order[start:start + mega]
        chunk.sort(key=lambda ex: ex.n_tokens)
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b:b + batch_size])
    rng.shuffle(batches)
    return batches


@dataclass(frozen=True)
class BatchSource:
    """What every batch of one offline run is built from: the shared embedding table,
    the critic targets' standardization and the device."""

    table: np.ndarray
    critic_scale: CriticScale
    device: torch.device


def split_draft_disjoint(
    draft_indices: Iterable[int], validation_fraction: float,
) -> tuple[set[int], set[int]]:
    """Partition draft indices into the training set's and the validation set's,
    so a draft is entirely in one of them.

    The distinct indices are shuffled with :data:`RANDOM_SEED` and the first
    ``validation_fraction`` form the validation set (FR-035).
    """
    ids = sorted(set(draft_indices))
    random.Random(RANDOM_SEED).shuffle(ids)
    n_validation = int(len(ids) * validation_fraction)
    return set(ids[n_validation:]), set(ids[:n_validation])


def require_embedding_width(
    model_config: DraftAgentConfig, width: int, cards_path: Path,
) -> None:
    """Refuse (``ValueError``) a checkpoint trained on card embeddings of another
    width than the stored ones, read under ``cards_path``."""
    if model_config.embedding_dim != width:
        raise ValueError(
            f"Checkpoint expects {model_config.embedding_dim}-wide card "
            f"embeddings, but stored card embeddings under {cards_path} are "
            f"{width}-wide. Re-run `sealed encode-cards` with the "
            "encoder this agent was trained on."
        )
