"""Tests for the converted card text wrapper."""

from __future__ import annotations

from cards.domain.converted_card._text import ConvertedCardText

# What the converter writes for Ishgard, the Holy See // Faith & Grief.
_ISHGARD = (
    "layout: adventure\n"
    "name: ishgard, the holy see\n"
    "types: land town\n"
    "activated[1]: {T}: add {W}.\n"
    "replacement: this land enters tapped.\n"
    "\n"
    "ALTERNATE\n"
    "\n"
    "name: faith & grief\n"
    "mana cost: {3}{W}{W}\n"
    "types: sorcery adventure\n"
    "spell[1]: return up to two target artifact and/or enchantment cards"
    " from your graveyard to your hand."
)

_BONECRUSHER = (
    "layout: adventure\n"
    "name: bonecrusher giant\n"
    "mana cost: {2}{R}\n"
    "types: creature giant\n"
    "power toughness: 4/3\n"
    "\n"
    "ALTERNATE\n"
    "\n"
    "name: stomp\n"
    "mana cost: {1}{R}\n"
    "types: instant adventure\n"
    "spell[1]: CARDNAME deals 2 damage to any target."
)


def test_a_land_fronted_card_has_no_mana_cost():
    assert ConvertedCardText(_ISHGARD).mana_cost_line() is None


def test_the_front_faces_mana_cost_wins_over_the_back_faces():
    assert ConvertedCardText(_BONECRUSHER).mana_cost_line() == "{2}{R}"


def test_a_single_faced_cards_mana_cost_is_read():
    text = "name: lightning bolt\nmana cost: {R}\ntypes: instant\nspell[1]: deal 3 damage."
    assert ConvertedCardText(text).mana_cost_line() == "{R}"


def test_the_name_is_the_front_faces_with_its_case():
    text = "  Name:  Fire \nmana cost: {1}{R}\nALTERNATE\nname: Ice\n"
    assert ConvertedCardText(text).name() == "Fire"


def test_a_text_without_a_name_line_has_no_name():
    assert ConvertedCardText("types: creature\n").name() is None
