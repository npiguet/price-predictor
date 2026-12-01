"""d3's tables: which states a grader grades, the leverage row's chance scale, and
the per-pick trend the report prints."""

from __future__ import annotations

import math

import numpy as np
import pytest
from draft_probes import d3_exchange as d3
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState


def _sample(pack_names: list[str], taken: str) -> pl.PickSample:
    state = RawPickState(np.zeros(1, np.int32), np.zeros(1, np.int8), np.zeros(1, np.int8),
                         np.zeros(1, np.int8), 1, 1, 0)
    return pl.PickSample("d0", 0, "gen4", "TST", state, pack_names, taken)


def test_a_state_is_graded_only_when_the_taken_card_and_every_choice_are():
    samples = [_sample(["a", "b"], "a"), _sample(["a", "c"], "a"), _sample(["a", "b"], "x"),
               _sample(["c", "a"], "a")]
    run = {p: {"argmax": np.array([1, 1, 0, 1])} for p in d3.POLICIES}
    grade = {"a": 1.0, "b": 2.0}
    assert d3.graded_states(samples, run, grade) == [0, 3]
    graded = d3.GradedStates("gen4", "g", samples, grade, [0, 3])
    row = graded.row("gen4", run["gen4"]["argmax"])
    assert (row.n, row.mean_delta, row.mean_grade_recorded, row.n_clusters) == (2, 0.5, 1.0, 1)
    assert (row.frac_better, row.frac_worse, row.agree_with_recorded) == (0.5, 0.0, 0.5)


def test_the_chance_baseline_needs_more_than_one_card_to_choose_from():
    move = {"size": np.array([4.0, 4.0, 1.0]), "kl14": np.zeros(3), "kl34": np.zeros(3),
            "dis": np.array([1.0, 0.0, 0.0]), "dis34": np.zeros(3)}
    four = d3._leverage_row(1, 2, np.array([True, True, False]), move)
    assert (four.n, four.random_baseline) == (2, 0.75)
    assert four.disagree_over_baseline == pytest.approx(0.5 / 0.75)
    assert four.disagree_over_logk == pytest.approx(0.5 / math.log(4))
    last = d3._leverage_row(1, 15, np.array([False, False, True]), move)
    assert all(math.isnan(v) for v in (last.random_baseline, last.disagree_over_baseline,
                                       last.disagree_over_logk))


def _lev(pick: int, n: int, value: float) -> d3.Leverage:
    return d3.Leverage(1, pick, n, 2.0, value, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0)


def test_the_trend_weighs_each_pick_by_its_states_and_leaves_nan_cells_out():
    lev = [_lev(1, 1, 1.0), _lev(1, 3, 3.0), _lev(2, 5, float("nan")), _lev(3, 1, 0.5),
           _lev(9, 1, 0.0), _lev(10, 1, -1.0)]
    assert d3.per_pick(lev, "kl_gen1_gen4") == [(1, 2.5), (3, 0.5), (9, 0.0), (10, -1.0)]
    key, early, late, rho = d3.pick_trend(lev, "kl_gen1_gen4")
    assert (key, early, late, rho) == ("kl_gen1_gen4", "1.5000", "-0.5000", "-1.000")
