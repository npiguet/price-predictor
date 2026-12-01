"""d2's pick-order pieces: the colour prior's gold split, read off the P1P1 states."""

from __future__ import annotations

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
