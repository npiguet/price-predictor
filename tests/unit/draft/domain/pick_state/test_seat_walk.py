"""The one-pass walk of a seat must match the reference ``build_state`` path.

``iter_seat_pick_states`` walks each drafter once and yields typed-token arrays
directly (perf). This test locks it to the tested-but-slow per-pick
``build_state`` semantics: for every (seat, pack, pick) the two must agree on
the per-type token multisets (name, packs_ago, pick_ago) and the taken card.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from draft.domain.draft_record import Booster, Drafter, DraftGeometry, DraftRecord
from draft.domain.pick_state import (
    NUM_TYPES,
    PickPosition,
    RawPickState,
    build_state,
    iter_seat_pick_states,
)


def _make_record(pod_size: int, packs: int, pack_size: int) -> DraftRecord:
    drafters = [Drafter("forge-full", [], 1.0) for _ in range(pod_size)]
    boosters = [
        Booster("TST", [f"k{k}_{j}" for j in range(pack_size)]) for k in range(pod_size * packs)
    ]
    return DraftRecord("d", "r", "t", drafters, boosters)


def _reference(record: DraftRecord, geo: DraftGeometry, at: PickPosition):
    """(per-type multiset, the taken card) from ``build_state``."""
    state = build_state(record, geo, at)
    tokens = [(c.token_type, c.name, c.packs_ago, c.pick_ago) for c in state.cards]
    return _by_type(tokens), state.pack_actions[state.target_index]


def _walked(state: RawPickState, names: list[str]):
    """The same of a walked state, whose cards are rows into ``names``."""
    columns = (state.type_idx, state.card_idx, state.packs_ago, state.pick_ago)
    tokens = [(int(t), names[c], int(pa), int(pk)) for t, c, pa, pk in zip(*columns)]
    return _by_type(tokens), names[state.card_idx[state.action_position]]


def _by_type(tokens) -> list[list[tuple[str, int, int]]]:
    """Order within a type group is insignificant: each group sorted."""
    return [
        sorted(token[1:] for token in tokens if token[0] == token_type)
        for token_type in range(NUM_TYPES)
    ]


@pytest.mark.parametrize(
    ("pod_size", "packs", "pack_size"),
    [(2, 1, 4), (4, 1, 4), (8, 3, 15), (4, 3, 6), (6, 2, 14), (3, 2, 7)],
)
def test_the_walk_matches_build_state(pod_size: int, packs: int, pack_size: int) -> None:
    record = _make_record(pod_size, packs, pack_size)
    geo = DraftGeometry.from_record(record)
    names = [card for booster in record.boosters for card in booster.picks]
    row = {name: i for i, name in enumerate(names)}

    for seat in range(pod_size):
        states = list(iter_seat_pick_states(geo, record.boosters, seat, row.get))
        assert [(s.pack_number, s.pick_number) for s in states] == list(
            product(range(1, packs + 1), range(1, pack_size + 1)))
        for state in states:
            at = PickPosition(seat, state.pack_number, state.pick_number)
            assert _walked(state, names) == _reference(record, geo, at), at


def test_a_card_without_an_embedding_is_no_token_and_no_action() -> None:
    """One drafter, one pack of two: the first pick takes the card that has none."""
    record = _make_record(pod_size=1, packs=1, pack_size=2)
    geo = DraftGeometry.from_record(record)

    first, second = iter_seat_pick_states(geo, record.boosters, 0, {"k0_1": 5}.get)

    assert first.card_idx.tolist() == [5]
    assert first.n_tokens == 1
    assert first.action_position == -1
    assert (second.card_idx.dtype, second.type_idx.dtype) == (np.int32, np.int8)
    assert second.action_position == 0
