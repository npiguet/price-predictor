"""d2's pick-order pieces: the colour prior's gold split, the per-card scalars, and
the comparisons with gen-1 (the human-order headline, the shift by category)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from draft_probes import d2_pickorder as d2
from draft_probes import probe_lib as pl

from draft.application.draft_pick_states import RawPickState

COLOURS = {"white": frozenset("W"), "azorius": frozenset("WU"), "relic": frozenset()}


def _p1(pack_names) -> pl.PickSample:
    n = len(pack_names)
    state = RawPickState(np.arange(n, dtype=np.int32), np.zeros(n, np.int8),
                         np.zeros(n, np.int8), np.zeros(n, np.int8), 1, 1, 0)
    return pl.PickSample("d0", 0, "gen4", "TST", state, list(pack_names), pack_names[0])


def test_a_card_weighs_its_colours_evenly_and_a_colourless_one_counts_as_c():
    assert d2.COLOURS == ["W", "U", "B", "R", "G", "C"]
    assert d2.identity_weights(frozenset("WU")).tolist() == [0.5, 0.5, 0, 0, 0, 0]
    assert d2.identity_weights(frozenset()).tolist() == [0, 0, 0, 0, 0, 1.0]


def test_the_colour_prior_reads_supply_mean_logit_and_argmax_lean_per_colour():
    p1 = [_p1(["white", "azorius", "relic", "white"])]
    cent = {"gen4": [np.array([1.0, 3.0, -2.0, -2.0])]}
    prior = d2.colour_prior(p1, cent, ["gen4"], COLOURS.__getitem__)
    assert prior["supply_share_pct"] == pytest.approx(
        {"W": 62.5, "U": 12.5, "B": 0, "R": 0, "G": 0, "C": 25.0})
    logit = prior["mean_centred_logit"]["gen4"]
    assert logit["W"] == pytest.approx((1.0 + 1.5 - 2.0) / 2.5)
    assert logit["U"] == pytest.approx(3.0)
    assert np.isnan(logit["B"])
    assert prior["argmax_lean_pp"]["gen4"]["U"] == pytest.approx(50.0 - 12.5)


def _runs(scalar: dict[str, dict[str, float]], appear: dict[str, int]) -> d2.Runs:
    return d2.Runs({}, scalar, Counter(appear), {}, {}, {})


def test_the_scalars_keep_the_cards_seen_often_enough_and_the_models_in_battery_order():
    scalar = {"gen4": {"a": 1.0, "b": 2.0, "c": 0.0}, "gen1": {"a": 3.0, "b": 1.0, "c": 5.0}}
    scalars = d2.Scalars.of(_runs(scalar, {"b": 5, "a": 5, "c": 4}), min_appearances=5)
    assert (scalars.gens, scalars.cards) == (["gen1", "gen4"], ["a", "b"])
    assert {g: y.tolist() for g, y in scalars.y().items()} == {"gen1": [3.0, 1.0],
                                                              "gen4": [1.0, 2.0]}


def _grades(y: dict[str, list[float]], human: list[float], category: list[str]) -> d2.Grades:
    n = len(human)
    sources = dict.fromkeys(d2.SOURCES, np.full(n, np.nan))
    sources[d2.HUMAN_SOURCE] = np.array(human)
    return d2.Grades(sources, np.zeros((n, 1)), np.array(category),
                     {g: np.array(v) for g, v in y.items()})


def test_the_headline_and_the_category_shift_compare_every_model_with_gen1():
    y = {"gen1": [1.0, 2.0, 3.0, 4.0], "gen4": [4.0, 3.0, 2.0, 1.0]}
    grades = _grades(y, [1.0, 2.0, np.nan, 4.0], ["creature", "creature", "other", "other"])
    head = d2.headline_vs_human(grades, n_boot=20)
    assert head["n_cards"] == 3
    assert head["spearman_vs_human"] == {"gen1": pytest.approx(1.0), "gen4": pytest.approx(-1.0)}
    assert list(head["vs_gen1"]) == ["gen4"]
    assert head["vs_gen1"]["gen4"]["delta_spearman"] == pytest.approx(-2.0)
    shift = d2.category_shift(grades)
    assert list(shift) == ["gen4"] and list(shift["gen4"]) == ["creature", "other"]
    assert shift["gen4"]["creature"]["n"] == 2
    assert shift["gen4"]["creature"]["mean_z_shift"] > 0 > shift["gen4"]["other"]["mean_z_shift"]


def test_without_gen1_there_is_no_comparison_to_make():
    grades = _grades({"gen4": [1.0, 2.0, 3.0]}, [3.0, 2.0, 1.0], ["other"] * 3)
    assert d2.headline_vs_human(grades, n_boot=5)["vs_gen1"] == {}
    assert d2.category_shift(grades) == {}
