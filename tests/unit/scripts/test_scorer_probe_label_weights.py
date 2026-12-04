"""T5c's pieces: the winnability axis, the one-card perturbation and the
per-deck central difference."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scorer_probes import t5c_label_weights as t5c


def test_winnability_is_the_mean_of_the_play_and_draw_labels():
    assert t5c.winnability(0.25, 0.75) == 0.5
    assert t5c.winnability(np.array([1.0, 0.0]), np.array([0.0, 0.0])).tolist() == [0.5, 0.0]


def test_perturbed_moves_one_card_text_block_and_leaves_the_rest():
    m = np.zeros((2, 3), dtype=np.float32)
    out = t5c.perturbed(m, 1, np.array([1.0, 2.0]), 2)
    assert out.dtype == np.float32 and m.sum() == 0.0
    assert out.tolist() == [[0, 0, 0], [1, 2, 0]]


def test_deck_sensitivity_averages_each_deck_central_difference():
    # score = sum of the text block: +delta adds n_text * delta, -delta takes it off
    probe = SimpleNamespace(score_matrices=lambda mats: np.array([m[:, :2].sum() for m in mats]))
    decks = [np.zeros((3, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float32)]
    got = t5c.deck_sensitivity(probe, decks, np.array([0.5, 0.25]), 2)
    assert got.tolist() == [0.75, 0.75]


def test_sensitivity_reports_the_mean_se_and_count():
    row = t5c.sensitivity(np.array([1.0, 3.0]), 0.4)
    assert row == {"mean_dscore_per_sd": 2.0, "se": 1.0, "n_decks": 2, "probe_r2": 0.4}
    empty = t5c.sensitivity(np.array([]), None)
    assert math.isnan(empty["mean_dscore_per_sd"]) and empty["n_decks"] == 0


def test_play_draw_r_is_the_pearson_correlation_of_the_two_labels():
    cards = pd.DataFrame({"shrunk_play_score": [0.1, 0.2, 0.3, 0.4],
                          "shrunk_draw_score": [0.4, 0.3, 0.2, 0.1]})
    assert math.isclose(t5c.play_draw_r(cards), -1.0)
