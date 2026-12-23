"""The padded batch the model reads, tensor by tensor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from draft.application.train_draft_agent.imitation._examples import DraftExample
from draft.application.train_draft_agent.imitation._loss import BatchSource, _collate
from draft.domain.pick_state import (
    TYPE_PACK,
    TYPE_PASSED,
    TYPE_POOL,
    TYPE_TAKEN,
    RawPickState,
)

_TABLE = np.array([[0.5, -1.0], [2.0, 3.0], [-4.0, 5.5]], dtype=np.float32)

#: Three cards at pack 2, pick 3, and one at pack 1, pick 1.
_LONG = RawPickState(
    card_idx=np.array([2, 0, 1], dtype=np.int32),
    type_idx=np.array([TYPE_POOL, TYPE_PACK, TYPE_TAKEN], dtype=np.int8),
    packs_ago=np.array([1, 0, 2], dtype=np.int8),
    pick_ago=np.array([4, 0, 3], dtype=np.int8),
    pack_number=2, pick_number=3, action_position=1,
)
_SHORT = RawPickState(
    card_idx=np.array([1], dtype=np.int32), type_idx=np.array([TYPE_PACK], dtype=np.int8),
    packs_ago=np.array([0], dtype=np.int8), pick_ago=np.array([0], dtype=np.int8),
    pack_number=1, pick_number=1, action_position=0,
)


def _padded(states):
    examples = [
        DraftExample(0, s.card_idx, s.type_idx, s.packs_ago, s.pick_ago, s.pack_number,
                     s.pick_number, True, s.action_position, True, 0.0) for s in states]
    return _collate(examples, BatchSource(_TABLE, 0.0, 1.0, torch.device("cpu")))


def test_states_are_padded_with_zeros_to_the_longest():
    batch = _padded([_LONG, _SHORT])

    expected = {
        "card_emb": torch.tensor([[[-4.0, 5.5], [0.5, -1.0], [2.0, 3.0]],
                                  [[2.0, 3.0], [0.0, 0.0], [0.0, 0.0]]], dtype=torch.float32),
        "type_idx": torch.tensor([[0, 1, 3], [1, 0, 0]]),
        "packs_ago": torch.tensor([[1, 0, 2], [0, 0, 0]]),
        "pick_ago": torch.tensor([[4, 0, 3], [0, 0, 0]]),
        "card_mask": torch.tensor([[True, True, True], [True, False, False]]),
        "pack_mask": torch.tensor([[False, True, False], [True, False, False]]),
        "pack_number": torch.tensor([2, 1]),
        "pick_number": torch.tensor([3, 1]),
    }
    for name, tensor in expected.items():
        got = getattr(batch, name)
        assert got.dtype == tensor.dtype, name
        assert torch.equal(got, tensor), name


@pytest.mark.parametrize("token_type", [TYPE_POOL, TYPE_PASSED, TYPE_TAKEN])
def test_only_the_cards_of_the_pack_can_be_picked(token_type):
    state = RawPickState(**{
        **{f: getattr(_LONG, f) for f in RawPickState.__slots__},
        "type_idx": np.array([token_type, TYPE_PACK, token_type], dtype=np.int8)})
    assert _padded([state]).pack_mask.tolist() == [[False, True, False]]
