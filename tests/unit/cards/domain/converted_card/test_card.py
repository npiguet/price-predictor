"""The Card entity: its validation, types and colours."""

from __future__ import annotations

import pytest

from cards.domain.converted_card._card import Card
from cards.domain.mana_cost import ManaCost


class TestCard:
    """Tests for the Card frozen dataclass."""

    def test_construction_with_all_fields(self):
        mana = ManaCost.parse("2 W W")
        card = Card(
            name="Serra Angel",
            types=["Creature"],
            supertypes=["Legendary"],
            subtypes=["Angel"],
            mana_cost=mana,
            converted_ability_text="Flying, vigilance",
            keywords=["flying", "vigilance"],
            power="4",
            toughness="4",
            loyalty=None,
            layout="normal",
            ability_count=2,
        )
        assert card.name == "Serra Angel"
        assert card.types == ["Creature"]
        assert card.supertypes == ["Legendary"]
        assert card.subtypes == ["Angel"]
        assert card.mana_cost is not None
        assert card.mana_cost.total_mana_value == 4.0
        assert card.converted_ability_text == "Flying, vigilance"
        assert card.keywords == ["flying", "vigilance"]
        assert card.power == "4"
        assert card.toughness == "4"
        assert card.loyalty is None
        assert card.layout == "normal"
        assert card.ability_count == 2

    def test_construction_with_minimal_fields(self):
        card = Card(name="Lightning Bolt", types=["Instant"])
        assert card.name == "Lightning Bolt"
        assert card.types == ["Instant"]
        assert card.supertypes == []
        assert card.subtypes == []
        assert card.mana_cost is None
        assert card.converted_ability_text is None
        assert card.keywords == []
        assert card.power is None
        assert card.toughness is None
        assert card.loyalty is None
        assert card.layout == "normal"
        assert card.ability_count == 0

    def test_null_optional_fields(self):
        card = Card(
            name="Ancestral Recall",
            types=["Instant"],
            mana_cost=None,
            converted_ability_text=None,
            power=None,
            toughness=None,
        )
        assert card.mana_cost is None
        assert card.converted_ability_text is None
        assert card.power is None
        assert card.toughness is None

    def test_star_power_toughness_is_valid(self):
        card = Card(
            name="Tarmogoyf",
            types=["Creature"],
            power="*",
            toughness="1+*",
        )
        assert card.power == "*"
        assert card.toughness == "1+*"

    def test_x_power_is_valid(self):
        card = Card(
            name="Stonecoil Serpent",
            types=["Creature"],
            power="X",
            toughness="X",
        )
        assert card.power == "X"
        assert card.toughness == "X"

    def test_invalid_power_raises_value_error(self):
        with pytest.raises(ValueError, match="power"):
            Card(name="Bad Card", types=["Creature"], power="abc")

    def test_invalid_toughness_raises_value_error(self):
        with pytest.raises(ValueError, match="toughness"):
            Card(name="Bad Card", types=["Creature"], toughness="abc")

    def test_empty_name_raises_value_error(self):
        with pytest.raises(ValueError, match="name"):
            Card(name="", types=["Creature"])

    def test_empty_types_raises_value_error(self):
        with pytest.raises(ValueError, match="type"):
            Card(name="Nameless", types=[])

    def test_invalid_layout_raises_value_error(self):
        with pytest.raises(ValueError, match="layout"):
            Card(name="Bad Layout", types=["Instant"], layout="transform")

    def test_valid_layouts(self):
        for layout in ("normal", "doublefaced", "split", "adventure", "modal", "flip"):
            card = Card(name="Test", types=["Instant"], layout=layout)
            assert card.layout == layout

    def test_frozen(self):
        card = Card(name="Bolt", types=["Instant"])
        with pytest.raises(AttributeError):
            card.name = "Changed"

    def test_colors_come_from_the_mana_cost_without_stated_colors(self):
        card = Card(name="Boros Charm", types=["Instant"], mana_cost=ManaCost.parse("R W"))
        assert card.colors() == frozenset({"R", "W"})
        assert not card.is_colorless()

    def test_devoid_or_no_mana_cost_is_colorless_without_stated_colors(self):
        devoid = Card(name="Barrage Tyrant", types=["Creature"],
                      mana_cost=ManaCost.parse("4 R"), converted_ability_text="devoid")
        no_cost = Card(name="Ornithopter Token", types=["Artifact"])
        assert devoid.is_colorless()
        assert no_cost.is_colorless()

    def test_stated_colors_win_over_the_mana_cost(self):
        vision = Card(name="Ancestral Vision", types=["Sorcery"], stated_colors=frozenset({"U"}))
        kobolds = Card(name="Crimson Kobolds", types=["Creature"],
                       mana_cost=ManaCost.parse("0"), stated_colors=frozenset({"R"}))
        assert vision.colors() == frozenset({"U"})
        assert kobolds.colors() == frozenset({"R"})
        assert not kobolds.is_colorless()
