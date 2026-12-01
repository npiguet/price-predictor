"""The scorer make_figures' data pieces: colour bands, the det-group rows, the
noncreature family tables."""

from __future__ import annotations

import pandas as pd
import pytest
from _lib.style import BLUE, GRAY, ORANGE, RED
from scorer_probes import make_figures as mf


@pytest.mark.parametrize(("v", "colour"), [(0.0, BLUE), (-0.05, ORANGE), (-0.1, ORANGE),
                                           (-0.2, RED), (float("nan"), RED)])
def test_card_class_values_take_three_bands(v, colour):
    assert mf.value_colour(v) == colour


@pytest.mark.parametrize(("v", "colour"), [(1.2, BLUE), (1.05, GRAY), (0.95, GRAY),
                                           (0.9, ORANGE)])
def test_lifts_are_preferred_at_par_or_refused(v, colour):
    assert mf.lift_colour(v) == colour


def test_det_groups_mark_the_cost_subsets_and_colour_by_z():
    n = {"color pips only": 5, "keywords": 9}
    assert mf.det_group_label("color pips only", n) == "   └ color pips only  [5]"
    assert mf.det_group_label("keywords", n) == "keywords  [9]"
    assert mf.det_group_colour({"group": "all 32", "z": 0.1}) == ORANGE
    assert mf.det_group_colour({"group": "keywords", "z": -2.5}) == BLUE
    assert mf.det_group_colour({"group": "keywords", "z": 1.0}) == GRAY


def _t8(tmp_path):
    rows = [("removal", "R", 900, 90, 60), ("buff", "R", 900, 30, 30),
            ("combat trick", "W", 100, 5, 10), ("removal", "W", 50, 5, 5),
            ("fog", "G", 850, 1, 4), ("removal", "RG", 10, 1, 1)]
    pd.DataFrame(rows, columns=["family", "colors", "avail", "taken", "expected"]).to_csv(
        tmp_path / "t8_noncreature_mix.csv", index=False)
    return tmp_path


def test_family_lifts_keep_the_well_offered_families_lowest_first(tmp_path):
    g = mf.family_lifts(_t8(tmp_path))
    assert list(g.index) == ["fog  (n=850)", "aura / equipment  (n=900)", "removal  (n=960)"]
    assert g.lift.tolist() == [0.25, 1.0, 96 / 66]


def test_colour_shares_are_percent_of_each_mono_colours_slots(tmp_path):
    rows = [(f, "U", 10, 0, 1) for f in mf.FAMILY_ORDER if f != "aura / equipment"]
    pd.read_csv(_t8(tmp_path) / "t8_noncreature_mix.csv").pipe(
        lambda df: pd.concat([df, pd.DataFrame(rows, columns=df.columns)])).to_csv(
        tmp_path / "t8_noncreature_mix.csv", index=False)
    piv = mf.colour_shares(tmp_path)
    assert list(piv.columns) == [*mf.FAMILY_ORDER, "everything else"]
    assert piv.loc["R", "removal"] == 75.0 and piv.loc["R", "aura / equipment"] == 25.0
    assert "RG" not in piv.index
    assert piv.loc["G", "everything else"] == 100.0
