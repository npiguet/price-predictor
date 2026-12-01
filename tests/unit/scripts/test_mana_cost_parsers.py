"""The scripts' brace-notation mana-cost readers, which read through
``price_predictor``'s ``ManaCost.parse_braces`` / ``mana_cost_symbols`` (scripts
review B4, D7). Rows pinned from the equivalence table over every mana-cost
line of a converted tree: mana value by CR 202.3 ({2/W} counts 2, a Phyrexian
symbol 1, X 0), colours by CR 105.2."""

from __future__ import annotations

import importlib

import pytest
from encoder_probes.c_common import parse_cost

from tests.unit.scripts.conftest import SCRIPTS


@pytest.mark.parametrize(("cost", "parsed"), [
    ("{2}{W}{U}", (2, "{W}{U}")),
    ("{G}", (0, "{G}")),
    ("{0}", (0, "")),
    ("{10}{G}", (10, "{G}")),
    ("{W}{2}", None),              # generic after a pip
    ("{1}{2}{W}", None),           # two generic symbols
    ("{2}{W/U}", None),            # a hybrid pip is not plain
    ("{X}{R}", None),
    ("{2} {W}", None),             # anything between the symbols
])
def test_the_encoder_probes_plain_cost(cost, parsed):
    assert parse_cost(cost) == parsed


def test_the_card_table_cost_columns(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS / "encoder_probes"))
    p0b = importlib.import_module("p0b_card_table")
    row = p0b.parse_cost("{1}{G}{G/W/P}{W}{2/W}")
    assert (row["mv"], row["generic"], row["n_sym"]) == (6.0, 1.0, 5)
    assert (row["pip_w"], row["pip_g"], row["pip_c"]) == (3, 2, 0)   # devotion counts
    assert (row["hybrid"], row["phyrexian"], row["has_x"]) == (1, 1, 0)
    assert p0b.parse_cost("{C/W}{C}")["pip_c"] == 2
    assert p0b.parse_cost(None) == p0b.parse_cost("")
