"""How a round robin's matches are shared out over the workers."""

from __future__ import annotations

import pytest

from sealed.infrastructure.forge_workers._round_robin import split_evenly


class TestSplitEvenly:
    def test_empty_sequence_yields_empty_chunks(self):
        assert split_evenly([], 3) == [[], [], []]

    def test_even_divide(self):
        assert split_evenly([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

    def test_uneven_divide_front_loads_remainder(self):
        # 9 items across 2 workers → 5, 4
        chunks = split_evenly(list(range(9)), 2)
        assert chunks == [[0, 1, 2, 3, 4], [5, 6, 7, 8]]

    def test_n_greater_than_len(self):
        # 2 items across 5 workers → first 2 get one each, rest are empty
        chunks = split_evenly([1, 2], 5)
        assert chunks == [[1], [2], [], [], []]

    def test_preserves_order(self):
        chunks = split_evenly([10, 20, 30, 40, 50], 3)
        assert chunks == [[10, 20], [30, 40], [50]]

    def test_rejects_non_positive_n(self):
        with pytest.raises(ValueError):
            split_evenly([1, 2, 3], 0)
