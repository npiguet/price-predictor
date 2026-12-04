"""Tests for the converted card text parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from price_predictor.domain.card_text import ConvertedCardText
from price_predictor.infrastructure.converted_card_parser import (
    parse_converted_cards,
    parse_converted_file,
    parse_converted_text,
)

FIXTURES = Path(__file__).resolve().parent.parent.parent / "fixtures" / "converted_cards"


# --- 1. Parse creature with power/toughness ---


def test_parse_creature_with_power_toughness():
    text = (FIXTURES / "grizzly_bears.txt").read_text()
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "grizzly bears"
    assert "Creature" in card.types
    assert "Bear" in card.subtypes
    assert card.mana_cost is not None
    assert card.mana_cost.total_mana_value == 2.0
    assert card.mana_cost.generic_mana == 1
    assert card.mana_cost.g == 1
    assert card.power == "2"
    assert card.toughness == "2"


# --- 2. Parse instant with spell ability ---


def test_parse_instant_with_spell_ability():
    text = (FIXTURES / "lightning_bolt.txt").read_text()
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "lightning bolt"
    assert "Instant" in card.types
    assert card.mana_cost is not None
    assert card.mana_cost.r == 1
    assert card.mana_cost.total_mana_value == 1.0
    assert card.ability_count == 1
    assert card.converted_ability_text is not None
    assert "3 damage" in card.converted_ability_text


# --- 3. Parse planeswalker with loyalty and multiple abilities ---


def test_parse_planeswalker_with_loyalty():
    text = (FIXTURES / "jace_the_mind_sculptor.txt").read_text()
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "jace, the mind sculptor"
    assert "Planeswalker" in card.types
    assert "Legendary" in card.supertypes
    assert "Jace" in card.subtypes
    assert card.mana_cost is not None
    assert card.mana_cost.u == 2
    assert card.mana_cost.generic_mana == 2
    assert card.mana_cost.total_mana_value == 4.0
    assert card.loyalty == "3"
    assert card.ability_count == 5
    assert card.converted_ability_text is not None


# --- 4. Missing optional fields still parse ---


def test_missing_optional_fields_still_parse():
    text = "name: Nameless One\ntypes: creature\n"
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "Nameless One"
    assert "Creature" in card.types
    assert card.mana_cost is None
    assert card.power is None
    assert card.toughness is None
    assert card.loyalty is None
    assert card.converted_ability_text is None
    assert card.ability_count == 0


# --- 5. Missing name raises ValueError ---


def test_missing_name_raises_value_error():
    text = "types: instant\nspell[1]: deal damage\n"
    with pytest.raises(ValueError, match="(?i)name"):
        parse_converted_text(ConvertedCardText(text))


# --- 6. Missing types raises ValueError ---


def test_missing_types_raises_value_error():
    text = "name: Bad Card\nspell[1]: deal damage\n"
    with pytest.raises(ValueError, match="(?i)types"):
        parse_converted_text(ConvertedCardText(text))


# --- 7. Empty text raises ValueError ---


def test_empty_text_raises_value_error():
    with pytest.raises(ValueError, match="(?i)empty"):
        parse_converted_text(ConvertedCardText(""))


def test_whitespace_only_raises_value_error():
    with pytest.raises(ValueError, match="(?i)empty"):
        parse_converted_text(ConvertedCardText("   \n\n  "))


# --- 8. parse_converted_file with valid file ---


def test_parse_converted_file_valid():
    card = parse_converted_file(FIXTURES / "grizzly_bears.txt")

    assert card is not None
    assert card.name == "grizzly bears"
    assert "Creature" in card.types
    assert card.power == "2"
    assert card.toughness == "2"


def test_parse_converted_file_malformed_returns_none(tmp_path: Path):
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("This has no name or types fields")
    card = parse_converted_file(bad_file)

    assert card is None


def test_parse_converted_file_nonexistent_returns_none(tmp_path: Path):
    card = parse_converted_file(tmp_path / "does_not_exist.txt")

    assert card is None


# --- 9. parse_converted_cards with directory containing fixtures ---


def test_parse_converted_cards_with_fixtures():
    cards, errors = parse_converted_cards(FIXTURES)

    assert len(cards) == 11
    assert len(errors) == 0
    names = {c.name for c in cards}
    assert "lightning bolt" in names
    assert "grizzly bears" in names
    assert "jace, the mind sculptor" in names
    assert "Serra Angel" in names
    assert "Delver of Secrets" in names
    assert "Sol Ring" in names
    assert "Ragavan, Nimble Pilferer" in names
    assert "Breeding Pool" in names
    assert "Fire" in names
    assert "Matter Reshaper" in names
    assert "Island" in names


# --- 10. parse_converted_cards with nonexistent directory ---


def test_parse_converted_cards_nonexistent_dir_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="(?i)does not exist"):
        parse_converted_cards(tmp_path / "nonexistent")


# --- 11. Empty output folder (no .txt files) raises ValueError ---


def test_parse_converted_cards_no_txt_files_raises(tmp_path: Path):
    # Directory exists but has no .txt files
    (tmp_path / "readme.md").write_text("not a card")
    with pytest.raises(ValueError, match="(?i)no .txt files"):
        parse_converted_cards(tmp_path)


# --- 12. Backward compatibility: printing data lines do not affect Card parsing ---


def test_printing_data_lines_produce_same_card():
    """Appending printing data lines to card text does not change the parsed Card entity.

    The parser should ignore the printing data fields (reserved, rarity, printings,
    set, legalities) and produce the same Card values. The printing_data field on Card
    should NOT be set by the parser.
    """
    base_text = (
        "name: Grizzly Bears\n"
        "mana cost: {1}{G}\n"
        "types: creature bear\n"
        "power toughness: 2/2\n"
    )
    with_printing_data_text = (
        base_text
        + "reserved: false\n"
        "rarity: common\n"
        "printings: 5\n"
        "set: 7ed\n"
        "legalities: commander, legacy, modern, pauper, penny, vintage\n"
    )
    card_base = parse_converted_text(ConvertedCardText(base_text))
    card_with_printing_data = parse_converted_text(ConvertedCardText(with_printing_data_text))

    # Core Card attributes must be identical
    assert card_with_printing_data.name == card_base.name
    assert card_with_printing_data.types == card_base.types
    assert card_with_printing_data.mana_cost == card_base.mana_cost
    assert card_with_printing_data.converted_ability_text == card_base.converted_ability_text
    assert card_with_printing_data.ability_count == card_base.ability_count
    assert card_with_printing_data.power == card_base.power
    assert card_with_printing_data.toughness == card_base.toughness

    # The parser does NOT populate printing_data
    assert card_with_printing_data.printing_data is None
    assert card_base.printing_data is None


# --- Stated colors: the colors: header line ---

# What the converter writes for Forge's ancestral_vision.txt (Colors:blue, no cost).
_ANCESTRAL_VISION = (
    "name: ancestral vision\n"
    "colors: blue\n"
    "types: sorcery\n"
    "alternate cost: suspend 4—{U}\n"
    "spell[1]: target player draws three cards."
)


def test_colors_line_gives_the_stated_colors():
    card = parse_converted_text(ConvertedCardText(_ANCESTRAL_VISION))

    assert card.mana_cost is None
    assert card.stated_colors == frozenset({"U"})
    assert card.colors() == frozenset({"U"})
    assert not card.is_colorless()


def test_colors_line_with_several_colors_and_colorless():
    several = (
        "name: stained glass token\ncolors: white blue black red green\ntypes: artifact creature"
    )
    colorless = "name: construct\ncolors: colorless\ntypes: artifact creature construct"

    assert parse_converted_text(ConvertedCardText(several)).stated_colors == frozenset("WUBRG")
    assert parse_converted_text(ConvertedCardText(colorless)).stated_colors == frozenset()
    assert parse_converted_text(ConvertedCardText(colorless)).is_colorless()


def test_colors_line_naming_no_color_raises_value_error():
    text = "name: odd\ncolors: purple\ntypes: sorcery"
    with pytest.raises(ValueError, match="colors"):
        parse_converted_text(ConvertedCardText(text))


def test_no_colors_line_leaves_colors_to_the_mana_cost():
    card = parse_converted_text(ConvertedCardText((FIXTURES / "grizzly_bears.txt").read_text()))

    assert card.stated_colors is None
    assert card.colors() == frozenset({"G"})


# --- Double-faced cards: header lines come from the front face ---


def test_a_back_faces_header_lines_are_not_the_cards():
    # Westvale Abbey: a colorless land without power and toughness, whose back
    # face, Ormendahl, is a black legendary 9/7 creature.
    text = (
        "layout: transform\n"
        "name: westvale abbey\n"
        "types: land\n"
        "activated[1]: {T}: add {C}.\n"
        "\n"
        "ALTERNATE\n"
        "\n"
        "name: ormendahl, profane prince\n"
        "colors: black\n"
        "types: legendary creature demon\n"
        "power toughness: 9/7\n"
        "static: flying"
    )
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "westvale abbey"
    assert card.types == ["Land"]
    assert card.supertypes == []
    assert card.subtypes == []
    assert card.power is None
    assert card.toughness is None
    assert card.stated_colors is None
    assert card.is_colorless()
    # The back face's ability lines are still the card's.
    assert card.converted_ability_text is not None
    assert "flying" in card.converted_ability_text


def test_a_front_faces_header_lines_win_over_the_back_faces():
    # Delver of Secrets: both faces have power and toughness.
    text = (
        "layout: transform\n"
        "name: delver of secrets\n"
        "mana cost: {U}\n"
        "types: creature human wizard\n"
        "power toughness: 1/1\n"
        "triggered: at the beginning of your upkeep, transform CARDNAME.\n"
        "\n"
        "ALTERNATE\n"
        "\n"
        "name: insectile aberration\n"
        "types: creature human insect\n"
        "power toughness: 3/2\n"
        "static: flying"
    )
    card = parse_converted_text(ConvertedCardText(text))

    assert card.name == "delver of secrets"
    assert card.subtypes == ["Human", "Wizard"]
    assert card.power == "1"
    assert card.toughness == "1"
    assert card.mana_cost is not None
    assert card.mana_cost.u == 1


# --- Ability line kinds, read from the gen3 converted tree ---

_AANGS_ICEBERG = (
    """name: aang's iceberg
mana cost: {2}{W}
types: enchantment
static: flash
activated[1]: waterbend {3}: sacrifice this enchantment. if you do, scry 2.
triggered: when this enchantment enters, exile up to one other target nonland permanent until """
    """this enchantment leaves the battlefield."""
)

_ADVANCED_FLORAL_INVOCATIONS = (
    """name: advanced floral invocations
mana cost: {B/G}
types: enchantment class
level[1]: landfall — whenever a land you control enters, mill two cards.
level[2]: {B/G}: whenever a land you control enters, creature cards in your graveyard """
    """perpetually get +1/+1.
level[3]: {4}{B/G}{B/G}: you may play lands and cast creature spells from your graveyard. """
    """if you cast a spell this way, that creature enters with a finality counter on it."""
)

_ABIDING_GRACE = """name: abiding grace
mana cost: {2}{W}
types: enchantment
triggered: at the beginning of your end step, choose one
option[1]: you gain 1 life.
option[2]: return target creature card with mana value 1 from your graveyard to the battlefield."""

_AETHER_SEARCHER = (
    """name: aether searcher
mana cost: {7}
types: artifact creature construct
power toughness: 6/4
draft: reveal CARDNAME as you draft it.
draft: reveal the next card you draft and note its name.
triggered: when CARDNAME enters, you may search your hand and/or library for a card with a name """
    """noted as you drafted cards named CARDNAME. you may cast it without paying its mana cost. """
    """if you searched your library this way, shuffle."""
)


def test_an_indexed_activated_line_counts():
    card = parse_converted_text(ConvertedCardText(_AANGS_ICEBERG))

    assert card.ability_count == 3
    assert "waterbend {3}: sacrifice this enchantment" in card.converted_ability_text


def test_every_level_line_of_a_leveler_counts():
    card = parse_converted_text(ConvertedCardText(_ADVANCED_FLORAL_INVOCATIONS))

    assert card.ability_count == 3
    assert card.converted_ability_text.startswith("landfall")


def test_every_option_line_of_a_modal_spell_counts():
    card = parse_converted_text(ConvertedCardText(_ABIDING_GRACE))

    assert card.ability_count == 3
    assert "you gain 1 life." in card.converted_ability_text


def test_draft_lines_count():
    card = parse_converted_text(ConvertedCardText(_AETHER_SEARCHER))

    assert card.ability_count == 3


@pytest.mark.parametrize(
    "text",
    [_AANGS_ICEBERG, _ADVANCED_FLORAL_INVOCATIONS, _ABIDING_GRACE, _AETHER_SEARCHER],
)
def test_header_lines_are_never_counted(text: str):
    card = parse_converted_text(ConvertedCardText(text))
    values = card.converted_ability_text.splitlines()

    for header_value in ("aang's iceberg", "{2}{W}", "enchantment", "6/4", "{7}"):
        assert header_value not in values


def test_a_text_line_is_a_header_line_not_an_ability():
    card = parse_converted_text(
        ConvertedCardText(_AETHER_SEARCHER + "\ntext: CARDNAME can be your commander.")
    )

    assert card.ability_count == 3
