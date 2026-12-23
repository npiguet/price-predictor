"""Pick states as the trainer and model tests need them: token types, no draft."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from draft.domain.pick_state import RawPickState


def pick_state(types: Sequence[int], action_position: int = 0) -> RawPickState:
    """The state at the first pick of a draft whose tokens are of ``types``: card ``i``
    is row ``i`` of the embedding table, just seen."""
    n = len(types)
    return RawPickState(
        card_idx=np.arange(n, dtype=np.int32),
        type_idx=np.array(types, dtype=np.int8),
        packs_ago=np.zeros(n, dtype=np.int8),
        pick_ago=np.zeros(n, dtype=np.int8),
        pack_number=1,
        pick_number=1,
        action_position=action_position,
    )
