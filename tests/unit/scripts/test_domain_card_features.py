"""``_domain.card_features``: the scorer probes' views of a card."""

from _domain.card import Card
from _domain.card_features import card_classes, card_features

BEARS = "name: grizzly bears\nmana cost: {1}{G}\ntypes: creature bear\npower toughness: 2/2"
SERRA = ("name: serra angel\nmana cost: {3}{W}{W}\ntypes: creature angel\n"
         "power toughness: 4/4\nstatic: flying\nstatic: vigilance")
BLADE = ("name: murder\nmana cost: {1}{B}{B}\ntypes: instant\n"
         "spell[1]: destroy target creature.")
GROWTH = ("name: giant growth\nmana cost: {G}\ntypes: instant\n"
          "spell[1]: target creature gets +3/+3 until end of turn.")


def test_a_creature_without_ability_lines_is_text_vanilla():
    f = card_features(Card.of(BEARS))
    assert f["vanilla"] and f["is_creature"] and (f["power"], f["toughness"]) == (2, 2)
    assert not card_features(Card.of(SERRA))["vanilla"]


def test_creature_keywords_come_from_static_lines():
    f = card_features(Card.of(SERRA))
    assert f["has_flying"] and f["has_evasion"] and f["combat_kw_count"] == 1


def test_noncreature_removal_and_draw():
    f = card_features(Card.of(BLADE))
    assert f["is_removal"] and not f["draws_cards"] and f["power"] is None


def test_card_classes():
    assert card_classes(Card.of(GROWTH))["is_trick"]
    assert not card_classes(Card.of(BLADE))["is_trick"]
    assert card_classes(Card.of("types: instant\nmana cost: {X}{U/R}")) | {"tok_len": 0} == {
        "is_trick": False, "is_counter": False, "is_pw": False, "is_vehicle": False,
        "makes_tokens": False, "x_cost": True, "hyb": True, "tok_len": 0}
