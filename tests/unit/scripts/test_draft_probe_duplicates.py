"""d8's duplicate probe: the matched pair, the two arms, and how one dose's
readings become the effect, the placebo and the buckets."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
from draft_probes import d8_duplicates as d8
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_PACK, TYPE_POOL

W, U = frozenset("W"), frozenset("U")


def test_the_pair_is_the_closest_coloured_same_identity_cards_first_in_pack_order():
    ids = [W, frozenset(), U, W, frozenset(), U, W]
    logits = np.array([0.0, 5.0, 1.0, 0.5, 5.0, 1.5, 1.0])
    assert d8.choose_pair(ids, logits) == (0.5, 0, 3)  # (0,3), (2,5), (3,6) tie: first wins
    assert d8.choose_pair([W, U, frozenset(), frozenset()], np.zeros(4)) is None


def _sample() -> pl.PickSample:
    types = [TYPE_POOL, TYPE_POOL, TYPE_POOL, TYPE_PACK, TYPE_PACK]
    state = RawPickState(np.array([10, 11, 12, 13, 14], np.int32), np.array(types, np.int8),
                         np.zeros(5, np.int8), np.zeros(5, np.int8), 2, 3, 3)
    return pl.PickSample("d0", 0, "gen4", "TST", state, ["x", "y"], "x")


def _pair(slots=(2, 0)) -> d8.Pair:
    return d8.Pair(_sample(), x=0, y=1, z=1, gap=0.1, cos=0.5, slots=list(slots),
                   x_row=13, y_row=14, pick=18)


def test_an_arm_overwrites_the_first_dose_slots_and_leaves_the_recorded_state_alone():
    pair = _pair()
    one, two = pair.arm(1, pair.x_row), pair.arm(2, pair.y_row)
    assert pl.payload_of(one).card_idx.tolist() == [10, 11, 13, 13, 14]
    assert pl.payload_of(two).card_idx.tolist() == [14, 11, 14, 13, 14]
    assert pair.sample.state.card_idx.tolist() == [10, 11, 12, 13, 14]


def test_the_effect_is_read_from_both_cards_and_the_placebo_from_the_third():
    readings = d8.Readings()
    readings.add(d8.Pair(_sample(), 0, 1, 2, 0.0, 0.5, [0], 0, 0, 18),
                 np.array([2.0, 0.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    # centred: X arm [1, -1, 0], Y arm [-1, 0, 1]
    assert (readings.eff_x, readings.eff_y, readings.placebo) == ([2.0], [1.0], [-1.0])
    row = d8.dose_result(readings, n_pairs=1)
    assert (row.effect_mean, row.effect_x, row.effect_y) == (1.5, 2.0, 1.0)
    assert row.placebo_mean == -1.0
    assert (row.by_pack, row.by_similarity) == ({}, [])  # too few readings


def test_a_pack_or_similarity_bucket_needs_more_than_fifty_readings():
    eff = np.arange(102, dtype=float)
    picks = np.array([1] * 51 + [16] * 51)  # pack 1 and pack 2
    packs = d8.by_pack(eff, picks)
    assert list(packs) == ["pack 1", "pack 2"]
    assert packs["pack 1"]["mean"] == pytest.approx(25.0)
    assert d8.by_pack(eff[:100], picks[:100]) == {"pack 1": packs["pack 1"]}
    sims = np.linspace(0.0, 1.0, 220)
    rows = d8.by_similarity(np.ones(220), sims)
    assert [(b.cos_lo, b.cos_hi) for b in rows] == [
        (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
    assert d8.by_similarity(np.ones(180), np.linspace(0.0, 1.0, 180)) == []


def test_a_dose_row_reads_back_from_the_output_with_its_buckets_typed():
    row = d8.DoseRow(0.1, 0.01, 0.2, 0.0, 0.0, 0.02, 7, {"pack 1": {"mean": 0.1}},
                     [d8.SimilarityBucket(0.0, 0.3, 0.05, 0.01, 60)])
    assert d8.DoseRow.read(asdict(row)) == row
