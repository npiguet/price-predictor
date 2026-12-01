"""d9's checkpoint signatures: the colour lean, the context-free share, and
each metric read against the strength and training-length axes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from draft_probes import d9_signatures as d9
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_PACK

COLOURS = {"white": frozenset("W"), "selesnya": frozenset("WG"), "blue": frozenset("U"),
           "izzet": frozenset("UR"), "black": frozenset("B"), "relic": frozenset()}


def _pack(*names: str) -> pl.PickSample:
    n = len(names)
    state = RawPickState(np.arange(n, dtype=np.int32), np.full(n, TYPE_PACK, np.int8),
                         np.zeros(n, np.int8), np.zeros(n, np.int8), 1, 1, 0)
    return pl.PickSample("d0", 0, "gen4", "TST", state, list(names), names[0])


def test_the_colour_lean_sets_white_green_cards_against_blue_red_ones():
    scalar = {"white": 1.0, "selesnya": 2.0, "blue": -1.0, "izzet": 0.0, "black": 9.0,
              "relic": 9.0}
    assert d9.colour_lean(scalar, COLOURS.__getitem__) == pytest.approx(1.5 - (-0.5))


def test_the_context_free_share_counts_only_packs_with_a_choice_and_known_cards():
    states = [_pack("a", "b"), _pack("b", "a"), _pack("a"), _pack("a", "x")]
    share = d9.context_free(states, {"a": 1.0, "b": 0.0}, [0, 0, 0, 0])
    assert share == 0.5
    assert math.isnan(d9.context_free([_pack("x", "y")], {}, [0]))


def _row(name: str, value: float) -> dict:
    subject = d9.SUBJECTS[name]
    return {"model": name, "margin": subject.margin, "picks": subject.picks, "m": value}


def test_a_metric_reads_against_both_axes_and_the_t2_pair_gap_over_its_range():
    rows = [_row("gen1", 0.0), _row("gen3", 1.0), _row(d9.SHORT, 2.0), _row(d9.LONG, 3.0)]
    rec = d9.metric_summary("m", rows, d9.Axes.of(rows))
    assert rec[d9.SHORT] == 2.0 and rec[d9.LONG] == 3.0
    assert rec["pair_gap_over_range"] == pytest.approx(1 / 3)
    margins = [d9.SUBJECTS[r["model"]].margin for r in rows]
    assert rec["r_margin"] == pytest.approx(np.corrcoef([0, 1, 2, 3], margins)[0, 1])


def test_a_skipped_t2_checkpoint_leaves_its_cell_empty_and_the_gap_undefined():
    rows = [_row("gen1", 0.0), _row("gen3", 1.0), _row(d9.LONG, 3.0)]
    rec = d9.metric_summary("m", rows, d9.Axes.of(rows))
    assert rec[d9.SHORT] is None
    assert math.isnan(rec["pair_gap_over_range"])
    assert d9.pair_cell(None, 6) == "   n/a"
    assert d9.pair_cell(0.5, 6) == " 0.500"
