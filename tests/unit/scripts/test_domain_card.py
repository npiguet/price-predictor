"""``_domain.card.Card``: one converted card text, parsed once."""

import numpy as np
from _domain.card import Card, Line, subtypes

FINKS = """name: kitchen finks
mana cost: {1}{G/W}{G/W}
types: creature ouphe
power toughness: 3/2
triggered: persist
triggered: when CARDNAME enters, you gain 2 life."""

FIRE_ICE = """layout: split
name: fire
mana cost: {1}{R}
types: instant
spell[1]: CARDNAME deals 2 damage divided as you choose among one or two targets.

ALTERNATE

name: ice
mana cost: {1}{U}
types: instant
spell[1]: tap target permanent. draw a card."""

ISLAND = """name: island
types: basic land island"""

SERRA = """name: serra angel
mana cost: {3}{W}{W}
types: creature angel
power toughness: 4/4
static: flying
static: vigilance"""


def test_line_parse_drops_the_ability_index():
    assert Line.parse("spell[1]: draw a card.") == Line("spell", "draw a card.")
    assert Line.parse("ALTERNATE") == Line("", "ALTERNATE")
    assert Line.parse("planeswalker[2]: [-1]: x") == Line("planeswalker", "[-1]: x")


def test_name_types_and_cost():
    card = Card.of(FINKS)
    assert card.name == "kitchen finks"
    assert card.type_words == ("creature", "ouphe")
    assert card.subtypes == ["ouphe"]
    assert card.is_creature and not card.is_land
    assert card.cost_text == "{1}{G/W}{G/W}"
    assert card.mana_value == 3
    assert card.colours == frozenset("GW")
    assert card.statline == (3, 2)


def test_types_are_words_not_substrings():
    card = Card.of(ISLAND)
    assert card.is_land
    assert card.has_type("island")
    assert not card.has_type("is")
    assert subtypes(card.type_words) == ["island"]
    assert card.cost_text is None and card.mana_cost is None and card.mana_value == 0


def test_front_face_fields_and_every_face_lines():
    card = Card.of(FIRE_ICE)
    assert card.name == "fire"
    assert card.cost_text == "{1}{R}"
    assert card.has_second_face
    assert card.values("name") == ("fire", "ice")
    assert "alternate" in card.lines and "" not in card.lines
    assert not Card.of(FINKS).has_second_face


def test_body_drops_the_header_lines_only():
    body = Card.of(FIRE_ICE).body
    assert "layout: split" in body and "power" not in body
    assert "name:" not in body and "types:" not in body and "mana cost:" not in body
    assert "\n\nalternate\n\n" in body


def test_statics_and_keywords():
    card = Card.of(SERRA)
    assert card.statics == ("flying", "vigilance")
    assert card.has_keyword("flying") and not card.has_keyword("reach")


def test_statline_reads_a_plain_numeric_pt_only():
    assert Card.of("types: creature\npower toughness: */1+*").statline is None
    assert Card.of("types: creature\npower toughness: -1/2").statline == (-1, 2)
    assert Card.of("types: creature").pt is None


def test_carries_the_embedding_without_comparing_it():
    emb = np.ones(3)
    card = Card.of(SERRA, emb)
    assert card.embedding is emb
    assert "embedding" not in repr(card)


MANALITH = ("name: manalith\nmana cost: {3}\ntypes: artifact\n"
            "activated[1]: {T}: add one mana of any color.")


def test_a_mana_rock_is_a_noncreature_nonland_artifact_tapping_for_mana():
    assert Card.of(MANALITH).is_mana_rock
    assert Card.of(MANALITH.replace("artifact", "artifact land")).is_mana_rock is False
    assert Card.of(MANALITH.replace("artifact", "artifact creature")).is_mana_rock is False
    assert not Card.of(MANALITH.replace("{T}: add", "sacrifice a creature: add")).is_mana_rock
    assert Card.of(MANALITH.replace("add one mana of any color", "add {C}{C}")).is_mana_rock


GRIZZLY = "mana cost: {1}{G}\ntypes: creature bear\npower toughness: 2/2"


def test_a_vanilla_creature_has_no_rules_text():
    assert Card.of("name: x\n" + GRIZZLY).is_vanilla
    assert not Card.of(GRIZZLY + "\nreplacement: CARDNAME enters tapped.").is_vanilla
    assert not Card.of(GRIZZLY + "\nalternate cost: {G}").is_vanilla
    assert not Card.of(GRIZZLY.replace("2/2", "*/2")).is_vanilla
    assert not Card.of(GRIZZLY.replace("creature", "artifact")).is_vanilla
    assert not Card.of(SERRA).is_vanilla


def test_removal_kind_is_the_first_removal_rule_matched():
    def kind(body, types="instant"):
        return Card.of(f"name: x\ntypes: {types}\n{body}").removal_kind

    assert kind("spell[1]: destroy all creatures. draw a card.") == "sweeper"
    assert kind("spell[1]: destroy target nonblack creature.") == "removal (destroy/exile)"
    assert kind("spell[1]: target creature you control fights target creature.") == (
        "removal (fight)")
    assert kind("spell[1]: CARDNAME deals 3 damage to any target.") == "removal (damage)"
    assert kind("spell[1]: target creature gets -3/-3 until end of turn.") == "removal (shrink)"
    assert kind("spell[1]: target player sacrifices a creature.") == "removal (edict)"
    assert kind("static: enchanted creature can't attack or block.",
                "enchantment aura") == "removal (lockdown)"
    assert kind("static: enchanted creature can't attack or block.") is None
    assert kind("triggered: when CARDNAME enters, exile target creature.", "creature")
    assert not Card.of(GRIZZLY).is_removal


def test_a_combat_trick_is_no_removal_and_meets_the_trick_rules():
    def trick(body, types="instant"):
        return Card.of(f"name: x\ntypes: {types}\n{body}").is_combat_trick

    assert trick("spell[1]: target creature gets +3/+3 until end of turn.")
    assert trick("spell[1]: target creature gains indestructible until end of turn.")
    assert trick("spell[1]: creatures you control get +1/+0 until end of turn.", "sorcery")
    assert trick("spell[1]: target creature can't block this turn.", "sorcery")
    assert not trick("spell[1]: target creature can't block this turn.", "enchantment")
    assert not trick("spell[1]: target creature gets +2/-2 until end of turn.")   # a shrink
    assert not trick("spell[1]: target creature gains flying.", "sorcery")
    assert not trick("static: creatures you control get +1/+1.", "creature")


def test_an_instant_targeting_a_creature_that_no_other_archetype_claims_is_a_trick():
    def trick(body, types="instant"):
        return Card.of(f"name: x\ntypes: {types}\n{body}").is_combat_trick

    assert trick("spell[1]: target creature gets +x/+x until end of turn.")       # Untamed Might
    assert trick("spell[1]: regenerate target creature.")
    assert not trick("spell[1]: regenerate target creature.", "sorcery")
    assert not trick("spell[1]: return target creature to its owner's hand.")      # bounce
    assert not trick("spell[1]: target creature's controller draws a card.")       # card draw


def test_single_valued_fields_come_from_the_front_face_only():
    town = Card.of("name: zanarkand\ntypes: land town\n\nALTERNATE\n\n"
                   "name: lasting fayth\nmana cost: {4}{G}{G}\ntypes: sorcery\n"
                   "power toughness: 1/1")
    assert town.cost_text is None and town.mana_value == 0 and town.pt is None
    assert town.field("mana cost") is None and town.values("mana cost") == ("{4}{g}{g}",)
