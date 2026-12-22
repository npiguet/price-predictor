"""Unit tests for the picker pools' validation split and training shuffle."""

from __future__ import annotations

import random

import numpy as np

from sealed.application.train_picker._pools import (
    PoolCardFlags,
    PreparedPool,
    _shuffle_train,
    _split_pools,
)
from sealed.application.train_picker._run import RANDOM_SEED

# --------------------------------------------------------------------------- #
# Pool split + shuffle determinism
# --------------------------------------------------------------------------- #

def _fake_pool(i: int) -> PreparedPool:
    arr = np.zeros((23, 4), dtype=np.float32)
    flags = np.zeros(23, dtype=bool)
    return PreparedPool(f"SET{i}", [f"c{i}"], arr, PoolCardFlags(flags, flags))


class TestSplitAndShuffle:
    def test_front_slice_is_validation(self):
        pools = [_fake_pool(i) for i in range(10)]
        validation, training = _split_pools(pools, 0.2)
        assert [p.set_code for p in validation] == ["SET0", "SET1"]
        assert [p.set_code for p in training] == [f"SET{i}" for i in range(2, 10)]

    def test_seed_42_deterministic_order(self):
        pools = [_fake_pool(i) for i in range(20)]
        _, training = _split_pools(pools, 0.2)
        order_a = [p.set_code for p in _shuffle_train(training, random.Random(RANDOM_SEED))]
        order_b = [p.set_code for p in _shuffle_train(training, random.Random(RANDOM_SEED))]
        assert order_a == order_b
        # The shuffle does reorder (not the identity), and the validation slice is
        # untouched by the shuffle (operates on training only).
        assert order_a != [p.set_code for p in training]
