"""T2 analysis: the derived columns and the model-comparison helpers."""

from __future__ import annotations

import pandas as pd
from scorer_probes import t2_analyze as t2a


def test_prepare_keeps_swapped_rows_and_derives_the_grouping_columns(tmp_path, capsys):
    path = tmp_path / "t2_card_values.csv"
    pd.DataFrame({
        "name": ["c", "r", "d", "o", "loo"],
        "v_swap": [0.1, 0.2, 0.3, 0.4, None],
        "v_loo_rel": [0.0, 0.0, 0.0, 0.0, 0.5],
        "is_creature": [1, 0, 0, 0, 0], "is_removal": [1, 1, 0, 0, 0],
        "draws_cards": [0, 0, 1, 0, 0], "mv": [7, 2, None, 4.5, 1],
        "power": [None, None, None, None, None], "det_power": [3, 0, 0, 0, 0],
        "rarity": ["rare", None, "special", "common", "common"],
    }).to_csv(path, index=False)
    df = t2a.prepare(path)
    assert "_loaded 5 rows; 4 with a usable v_swap; 1 further rows" in capsys.readouterr().out
    assert list(df["category"]) == ["creature", "removal", "card draw", "other noncreature"]
    assert list(df["mv_bucket"]) == ["6+", "2", "0-1", "6+"]
    assert list(df["power"]) == [3, 0, 0, 0] and list(df["has_flying"]) == [0, 0, 0, 0]
    assert list(df["rar_rare"]) == [1, 0, 0, 0] and list(df["rar_unknown"]) == [0, 1, 1, 0]


def test_models_agree_only_on_the_same_rows():
    assert t2a.models_agree({"n": 10}, {"n": 10})
    assert not t2a.models_agree({"n": 10}, {"n": 9})
    assert not t2a.models_agree(None, {"n": 10})


def test_shrink_cell():
    assert t2a.shrink_cell(0.4, -0.1) == "+75%"
    assert t2a.shrink_cell(0.0, 0.1) == "--"
