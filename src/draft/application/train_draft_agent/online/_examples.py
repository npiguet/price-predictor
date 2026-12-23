"""One gen-3 learner pick as a training example, and its padded, device-resident batch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from draft.domain.agent_model import PickBatch
from draft.domain.pick_state import RawPickState


@dataclass(slots=True)
class OnlineExample:
    """One learner ``(draft, seat, pack, pick)`` state, whose taken card has an
    embedding.

    Trimmed against gen-2's ``RLExample``: no critic target, no GAE
    value cache, and no ``learner_active`` flag — non-learner picks are never
    materialised at all, since nothing but the policy gradient consumes them.
    """

    state: RawPickState       # its card_idx are rows into RoundBatch.table
    advantage: float = 0.0    # the drafter's shared, detached A (§4)

    @property
    def n_tokens(self) -> int:
        return self.state.n_tokens


@dataclass
class _Batch:
    picks: PickBatch
    action_token: torch.Tensor  # (B,) absolute index of the taken PACK token
    advantage: torch.Tensor     # (B,)


def _collate(
    batch: list[OnlineExample], table: np.ndarray, device: torch.device,
) -> _Batch:
    """Pad to the batch's longest example and place every tensor on ``device``.

    Padding is per batch (length bucketing keeps it small) and the whole batch
    moves in a handful of transfers — never one per item (Principle VIII).
    """
    return _Batch(
        picks=PickBatch.padded([ex.state for ex in batch], table, device),
        action_token=torch.tensor([ex.state.action_position for ex in batch], device=device),
        advantage=torch.tensor(
            [ex.advantage for ex in batch], device=device, dtype=torch.float32,
        ),
    )
