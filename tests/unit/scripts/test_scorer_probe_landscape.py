"""T0's per-deck macro features."""

from __future__ import annotations

import math

import numpy as np
from scorer_probes import t0_landscape as t0

from sealed.domain import card_embedding_layout as layout


def _det(is_land: bool, mv: float, pips: list[float]) -> np.ndarray:
    det = np.zeros(layout.FEATURE_COUNT)
    det[layout.IS_LAND] = float(is_land)
    det[layout.MANA_VALUE] = mv
    det[layout.COLOR_PIPS] = pips
    return det


def test_mana_shape_counts_nonlands_curve_and_pip_shares():
    det = np.stack([_det(False, 2, [1, 0, 0, 0, 0]), _det(False, 4, [2, 1, 0, 0, 0]),
                    _det(False, 6, [0, 0, 0, 0, 1]), _det(True, 0, [0, 0, 0, 0, 0])])
    shape = t0.mana_shape(det)
    assert (shape["n_nonlands"], shape["n_nonbasic_lands"], shape["n_colors"]) == (3, 1, 3)
    assert (shape["avg_mv"], shape["mv_le2"], shape["mv_3_4"], shape["mv_ge5"],
            shape["mv_ge6"]) == (4.0, 1, 1, 1, 1)
    assert shape["primary_pip_share"] == 0.6 and shape["splash_pips"] == 1.0
    assert t0.mana_shape(np.stack([_det(True, 0, [0] * 5)])) is None


def test_card_counts_keep_the_column_order_and_count_noncreature_draw():
    creature = {"is_creature": True, "is_removal": False, "has_evasion": True, "has_flying": True,
                "vanilla": False, "draws_cards": True, "is_instant": False, "is_sorcery": False,
                "is_aura": False, "is_equipment": False, "power": 2.0, "toughness": None}
    nonland = {**creature, "is_creature": False, "is_instant": True, "has_evasion": False,
             "has_flying": False, "power": None, "toughness": None}
    counts = t0.card_counts([creature, nonland])
    assert list(counts) == ["n_creatures", "n_removal", "n_evasion", "n_flying", "n_vanilla",
                            "n_carddraw", "n_instant", "n_sorcery", "n_aura", "n_equipment",
                            "sum_power", "sum_tough"]
    assert (counts["n_creatures"], counts["n_carddraw"], counts["n_instant"]) == (1, 1, 1)
    assert (counts["sum_power"], counts["sum_tough"]) == (2.0, 0.0)


def test_mean_label_skips_unlabelled_cards():
    labels = [{"x": 1.0}, None, {"x": None}, {"x": 3.0}]
    assert t0.mean_label(labels, "x") == 2.0
    assert math.isnan(t0.mean_label([None], "x"))
