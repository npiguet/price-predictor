"""rarity_probe's MTGJSON reader: each name's lowest and highest printed rarity."""

from __future__ import annotations

import json

import pandas as pd
from scorer_probes import rarity_probe as rp

DATA = {"data": {
    "AAA": {"cards": [{"name": "Bolt", "rarity": "common"},
                      {"name": "Dragon", "rarity": "mythic"},
                      {"name": "", "rarity": "rare"},
                      {"rarity": "common"}]},
    "BBB": [{"name": "Bolt", "rarity": "rare"}, {"name": "Promo", "rarity": "special"}],
    "CCC": {"name": "no cards"},
}}


def test_printings_skip_unnamed_and_unranked_cards():
    assert list(rp.printings(DATA)) == [("Bolt", 0), ("Dragon", 3), ("Bolt", 2)]


def test_the_range_spans_every_printing(tmp_path):
    path = tmp_path / "AllPrintings.json"
    path.write_text(json.dumps(DATA), encoding="utf-8")
    assert rp.rarity_range(path) == {"Bolt": [0, 2], "Dragon": [3, 3]}


def test_a_cell_needs_min_cell_cards():
    s = pd.DataFrame({"sp": [0.01] * rp.MIN_CELL})
    assert rp.cell(s, "C") == f"C:+0.0100(n={rp.MIN_CELL})"
    assert rp.cell(s.iloc[1:], "U") == "U:--"
