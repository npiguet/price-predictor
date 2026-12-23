"""What a drafter has seen when it makes one pick, as typed tokens with recency.

The cards of a state are in one of four groups: the draft pool, the current
pack (the legal actions), the cards passed this pack whose fate is open, and the
cards known to be taken by others. Three producers build it from different
inputs and must agree, which the equivalence tests hold: :func:`build_state` for
one pick of a finished record, :func:`iter_seat_pick_states` for every pick of a
seat in one walk (as rows of an embedding table, what the trainers read), and
:class:`OnlineDraftStateTracker` for a live draft, pick by pick.

Hides the order the groups are laid out in, how a pack that comes back round the
table shows what others took from it, and how recency is counted and frozen.
"""

from draft.domain.pick_state._from_record import build_state
from draft.domain.pick_state._live import OnlineDraftStateTracker
from draft.domain.pick_state._seat_walk import RawPickState, iter_seat_pick_states
from draft.domain.pick_state._tokens import (
    NUM_TYPES,
    TYPE_PACK,
    TYPE_PASSED,
    TYPE_POOL,
    TYPE_TAKEN,
    DraftState,
    PickPosition,
)

__all__ = [
    "NUM_TYPES",
    "TYPE_PACK",
    "TYPE_PASSED",
    "TYPE_POOL",
    "TYPE_TAKEN",
    "DraftState",
    "OnlineDraftStateTracker",
    "PickPosition",
    "RawPickState",
    "build_state",
    "iter_seat_pick_states",
]
