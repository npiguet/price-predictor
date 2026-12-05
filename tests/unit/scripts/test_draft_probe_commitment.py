"""d4's estimator: donors from other drafts at the same clock, the pool share of a
card's own and other colours, and the within-cell slope pooled over cells."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from draft_probes import d4_commitment as d4
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_PACK, TYPE_POOL


def _state(types) -> RawPickState:
    n = len(types)
    return RawPickState(np.arange(n, dtype=np.int32), np.asarray(types, np.int8),
                        np.zeros(n, np.int8), np.zeros(n, np.int8), 1, 3, n - 1)


def _sample(draft_id: str, pack_names=("a",)) -> pl.PickSample:
    state = _state([TYPE_POOL, TYPE_POOL, TYPE_PACK])
    return pl.PickSample(draft_id, 0, "gen4", "TST", state, list(pack_names), pack_names[0])


def test_the_slope_pools_within_cell_deviations_and_skips_cells_without_one():
    cells = {
        "steep": [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0)],    # slope 2, spread 1
        "flat": [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)],     # slope 0, spread 1
        "short": [(0.0, 0.0), (1.0, 9.0)],                # too few donors
        "constant": [(0.3, 0.0), (0.3, 5.0), (0.3, 1.0)],  # no variation in the share
    }
    assert d4.slope_of(cells) == (1.0, 2, 1.0)
    slope, n, spread = d4.slope_of({"short": cells["short"]})
    assert (math.isnan(slope), n, math.isnan(spread)) == (True, 0, True)


def test_each_receiver_gets_donors_from_other_drafts_at_its_clock():
    pool = [_sample(f"d{i // 2}") for i in range(8)]  # two drafters per draft
    draw = d4.DonorDraw(receivers=3, donors=2, rng=random.Random(1))
    work = draw.transplants(16, pool, lambda donor: np.zeros(5))
    assert len(work) == 3 * 2
    assert all(item.clock == 16 for item in work)
    assert all(item.donor is not item.receiver.state for item in work)
    for item in work:
        assert next(s for s in pool if s.state is item.donor).draft_id != item.receiver.draft_id
    assert [item.receiver_no for item in work] == [0, 0, 1, 1, 2, 2]
    assert d4.DonorDraw(3, 8, random.Random(1)).transplants(16, pool, np.zeros) == []


def test_a_gold_card_reads_the_mean_pool_share_of_its_colours_and_the_placebo_the_rest():
    colours = {"gold": frozenset("WU"), "relic": frozenset()}.__getitem__
    frac = np.array([0.4, 0.2, 0.1, 0.0, 0.3])
    item = d4.Transplant(8, _sample("d0", ("gold", "relic")), 0,
                         _state([TYPE_POOL, TYPE_PACK, TYPE_PACK, TYPE_PACK]), frac)
    pull = d4.Pull()
    pull.add(item, np.array([3.0, 1.0]), colours)
    assert pull.own[8] == {("d0", 0, 0, 0): [(pytest.approx(0.3), 1.0)]}
    assert pull.other[8] == {("d0", 0, 0, 0): [(pytest.approx(0.4 / 3), 1.0)]}
    assert pull.share[8] == [0.25]
