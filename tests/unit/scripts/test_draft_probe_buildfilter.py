"""d6's build-filter probe: the within-pack grading, the per-card residual
records, and the tables read from them."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from draft_probes import d6_buildfilter as d6
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_PACK


def test_a_grader_ranks_the_pack_best_first_whichever_way_its_values_point():
    names = ["a", "b", "c", "d", "x"]
    values = {"a": 3.0, "b": 1.0, "c": 2.0, "d": 4.0}
    high = d6.Grader("play", values, higher_is_better=True).percentiles(names)
    low = d6.Grader("human", values, higher_is_better=False).percentiles(names)
    assert high[:4].tolist() == pytest.approx([2 / 3, 0.0, 1 / 3, 1.0])
    assert low[:4].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3, 0.0])
    assert math.isnan(high[4])
    assert d6.Grader("play", values, True).percentiles(["a", "b", "c", "x"]) is None


def _sample(names: list[str]) -> pl.PickSample:
    n = len(names)
    state = RawPickState(np.arange(n, dtype=np.int32), np.full(n, TYPE_PACK, np.int8),
                         np.zeros(n, np.int8), np.zeros(n, np.int8), 2, 5, 0)
    return pl.PickSample("d0", 3, "gen4", "TST", state, names, names[0])


def test_each_graded_card_carries_the_model_residuals_and_whether_it_is_on_lane():
    names = ["w", "u", "c", "wu", "unknown"]
    colours = {"w": frozenset("W"), "u": frozenset("U"), "c": frozenset(),
               "wu": frozenset("WU"), "unknown": frozenset("B")}
    logits = {"gen1": np.zeros(5), "gen3": np.ones(5), "gen4": np.arange(5.0),
              "gen4b": np.full(5, 2.0)}
    build = d6.CardRows({g: [v] for g, v in logits.items()}, {("d0", 3): frozenset("WG")},
                        colours.__getitem__)
    grader = d6.Grader("human", {"w": 1.0, "u": 2.0, "c": 3.0, "wu": 4.0}, False)
    rows = build.of_state(0, _sample(names), grader)
    assert [r["on_lane"] for r in rows] == [True, False, True, False]
    assert rows[3] == {"grader": "human", "pack": 2, "pick": 5, "pctl": 0.0, "on_lane": False,
                       "d41": 3.0, "d43": 2.0, "d31": 1.0, "sib": 1.0, "g4": 3.0}


def test_the_lane_table_lists_on_lane_first_and_the_pick_profile_drops_thin_cells():
    n = d6.MIN_PICK_CELL
    cards = pd.DataFrame({"grader": ["human"] * (n + 1), "on_lane": [False] + [True] * n,
                          "pick": [1] * n + [2], "pack": [1] * (n + 1),
                          "d41": 1.0, "abs_d41": 1.0, "abs_d31": 0.5, "abs_sib": 2.0})
    assert [r["on_lane"] for r in d6.lane_rows(cards)] == [True, False]
    assert [(r["pack"], r["pick"], r["n"]) for r in d6.pick_rows(cards)] == [(1, 1, n)]
