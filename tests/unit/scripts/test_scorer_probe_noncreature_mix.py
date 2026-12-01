"""T8's archetype rule table, its take tallies and what it collects per deck."""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace

from _domain.card import Card
from scorer_probes.t8_noncreature_mix import (
    ARCHETYPE_RULES,
    Collected,
    TakeTally,
    by_label_rank,
    classify,
    table,
)


def _kind(body: str, types: str = "instant") -> str:
    return classify(Card.of(f"name: x\ntypes: {types}\n{body}"))


def test_the_rule_table_keeps_its_first_match_order():
    assert [name for name, _ in ARCHETYPE_RULES] == [
        "planeswalker", "removal", "interaction", "combat trick", "buff", "value",
        "residual trick"]


def test_the_first_matching_rule_wins():
    assert _kind("planeswalker[1]: [-2]: CARDNAME deals 3 damage to any target.",
                 "legendary planeswalker chandra") == "planeswalker"
    assert _kind("spell[1]: CARDNAME deals 2 damage to any target. draw a card.") == \
        "removal (damage)"
    assert _kind("spell[1]: counter target spell. draw a card.") == "counterspell"
    assert _kind("spell[1]: target creature gets +3/+3 until end of turn. draw a card.") == \
        "combat trick"
    assert _kind("triggered: whenever equipped creature deals combat damage, draw a card.\n"
                 "static: equipped creature gets +1/+0.", "artifact equipment") == \
        "buff (aura/equipment)"
    assert _kind("spell[1]: draw two cards.", "sorcery") == "card draw"


def test_the_residual_trick_is_an_instant_only_and_other_is_the_default():
    assert _kind("spell[1]: regenerate target creature.") == "combat trick"
    assert _kind("spell[1]: regenerate target creature.", "sorcery") == "other"


def test_a_take_tally_is_nan_where_it_is_empty():
    t = TakeTally()
    assert math.isnan(t.rate) and math.isnan(t.lift)
    t.add({"avail": 4, "taken": 1, "expected": 2.0})
    assert (t.rate, t.lift) == (0.25, 0.5)


def _row(**kw):
    return {"deck": 0, "family": "other", "label": 0.1, "avail": 1, "taken": 0,
            "expected": 0.5, **kw}


def test_table_drops_thin_keys_and_sorts_by_take_rate():
    rows = [_row(detail="a", taken=1), _row(detail="a"), _row(detail="b", taken=1),
            _row(detail="c")]
    out = table(rows, "detail", min_avail=1)
    assert [k for k, _ in out] == ["b", "a", "c"]
    assert [k for k, _ in table(rows, "detail", min_avail=2)] == ["a"]


def test_the_depth_table_prints_nan_for_an_empty_rank():
    rows = [_row(family="removal", taken=1, expected=0.5), _row(label=0.3)]
    lines = by_label_rank(rows, depth=2).splitlines()
    assert lines[2] == "| 1 | 100.0% | 2.00 | 0.0% | 0.00 |"
    assert lines[3] == "| 2 | nan% | nan | nan% | nan |"


def _info(colors, kind="spell", detail="card draw"):
    return SimpleNamespace(colors=frozenset(colors), is_land=kind == "land",
                           is_creature=kind == "creature", detail=detail, mv=2.0, q=0.1)


class _Book:
    def __init__(self, cards):
        self.cards = cards

    def get(self, name):
        return self.cards.get(name)


def test_collected_counts_slots_shape_and_on_colour_choices():
    book = _Book({"bear": _info("G", "creature"), "forest": _info("", "land"),
                  "growth": _info("G", detail="combat trick"), "bolt": _info("R"),
                  "rock": _info("", detail="ramp / fixing"), "charm": _info("GW")})
    deck = SimpleNamespace(set_code="M10",
                           cards=["bear", "bear", "growth", "rock", "charm", "forest", "Forest"])
    got = Collected()
    got.add_pair(book, 3, ["bear", "bear", "bear", "growth", "rock", "bolt", "charm"], deck)

    assert got.deck_shape == [(2, 3)]
    assert got.slots == Counter({"combat trick": 1, "ramp / fixing": 1, "card draw": 1})
    assert got.slots_by_color == {"G": Counter({"combat trick": 1}),
                                  "C": Counter({"ramp / fixing": 1})}
    assert (got.creatures.avail, got.creatures.taken) == (3, 2)
    assert [r["name"] for r in got.rows] == ["growth", "rock", "charm"]   # bolt is off colour
    assert got.rows[0]["deck"] == 3 and got.rows[0]["set"] == "M10"
    assert got.rows[2]["colors"] == "GW" and got.rows[2]["deck_colors"] == "GW"
