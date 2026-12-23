"""Corpus-shaping helpers shared by every draft-agent trainer.

The pieces that sit *between* a ``DraftRecord`` and a minibatch and that the
imitation (gen-1), offline-RL (gen-2), and online GRPO (gen-3) trainers all need
identically. ``length_bucketed_batches`` is generic over the example type: it
only requires an ``n_tokens`` attribute.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Protocol, TypeVar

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
