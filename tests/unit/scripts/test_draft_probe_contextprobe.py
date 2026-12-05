"""d7's CONTEXT-token probes: the per-state targets, the draft-disjoint split,
and which pick windows are fitted."""

from __future__ import annotations

import numpy as np
from draft_probes import d7_contextprobe as d7
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_PACK, TYPE_POOL


def _sample(draft_id: str, seat: int, pick: int) -> pl.PickSample:
    state = RawPickState(np.array([0, 1, 2], np.int32),
                         np.array([TYPE_POOL, TYPE_POOL, TYPE_PACK], np.int8),
                         np.zeros(3, np.int8), np.zeros(3, np.int8), 1, pick, 2)
    return pl.PickSample(draft_id, seat, "gen4", "TST", state, ["c"], "c")


def test_each_state_reads_its_drafter_targets_and_every_fourth_draft_is_in_the_validation_set():
    samples = [_sample(f"d{k}", 0, k + 1) for k in range(5)] + [_sample("d0", 1, 2)]
    targets = d7.DrafterTargets(
        {(s.draft_id, s.seat): np.full(5, float(s.seat), np.float32) for s in samples},
        {(s.draft_id, s.seat): 10.0 * s.seat + s.state.pick_number for s in samples})
    colour_of_row = [frozenset("W"), frozenset(), frozenset("G")]
    data = d7.ProbeData.of(samples, targets, colour_of_row)
    assert data.is_validation.tolist() == [True, False, False, False, True, True]  # d0 and d4
    assert data.y_rew.tolist() == [1, 2, 3, 4, 5, 12]
    assert data.y_col[-1].tolist() == [1.0] * 5
    assert data.pick_abs.tolist() == [1, 2, 3, 4, 5, 2]
    assert data.pool_frac[0].tolist() == [0.5, 0, 0, 0, 0]


def test_a_window_with_too_few_training_or_validation_states_is_not_fitted():
    n = d7.MIN_TRAINING + d7.MIN_VALIDATION
    data = d7.ProbeData(y_col=np.zeros((n, 5)), y_rew=np.zeros(n), pool_frac=np.zeros((n, 5)),
                        pick_abs=np.ones(n, int),
                        is_validation=np.arange(n) < d7.MIN_VALIDATION - 1)
    assert d7.bucket_row(np.zeros((n, 4)), data, 1, 5) is None
    assert d7.model_rows(np.ones((n, 4)), data) == []


def test_a_full_window_reports_its_counts_and_the_three_probes():
    rng = np.random.default_rng(0)
    n = d7.MIN_TRAINING + d7.MIN_VALIDATION
    data = d7.ProbeData(y_col=rng.integers(0, 2, (n, 5)).astype(float), y_rew=rng.normal(size=n),
                        pool_frac=rng.random((n, 5)), pick_abs=np.full(n, 3),
                        is_validation=np.arange(n) < d7.MIN_VALIDATION)
    (row,) = d7.model_rows(rng.normal(size=(n, 4)), data)
    assert (row.pick_lo, row.pick_hi, row.n_training, row.n_validation) == (
        1, 5, d7.MIN_TRAINING, d7.MIN_VALIDATION)
    assert 0.0 <= row.colour_auc <= 1.0
