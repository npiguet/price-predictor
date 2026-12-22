"""Tests for domain value objects."""

import pytest

from cards.domain.mana_cost import ManaCost, cost_colours, mana_cost_symbols


class TestManaCostParse:
    """Tests for ManaCost.parse() with Forge mana format."""

    def test_parse_two_generic_two_white(self):
        mc = ManaCost.parse("2 W W")
        assert mc is not None
        assert mc.total_mana_value == 4.0
        assert mc.generic_mana == 2
        assert mc.w == 2
        assert mc.u == 0
        assert mc.b == 0
        assert mc.r == 0
        assert mc.g == 0
        assert mc.color_count == 1
        assert mc.has_x is False

    def test_parse_single_red(self):
        mc = ManaCost.parse("R")
        assert mc is not None
        assert mc.total_mana_value == 1.0
        assert mc.generic_mana == 0
        assert mc.r == 1
        assert mc.color_count == 1

    def test_parse_generic_plus_two_colors(self):
        mc = ManaCost.parse("1 U R")
        assert mc is not None
        assert mc.total_mana_value == 3.0
        assert mc.generic_mana == 1
        assert mc.u == 1
        assert mc.r == 1
        assert mc.color_count == 2

    def test_parse_x_mana(self):
        mc = ManaCost.parse("X R")
        assert mc is not None
        assert mc.total_mana_value == 1.0
        assert mc.has_x is True
        assert mc.r == 1

    def test_parse_hybrid_mana(self):
        mc = ManaCost.parse("WU WU")
        assert mc is not None
        assert mc.has_hybrid is True
        assert mc.total_mana_value == 2.0
        assert mc.w >= 1
        assert mc.u >= 1

    def test_parse_phyrexian_mana(self):
        mc = ManaCost.parse("WP")
        assert mc is not None
        assert mc.has_phyrexian is True
        assert mc.total_mana_value == 1.0
        assert mc.w >= 1

    def test_parse_colorless_mana(self):
        mc = ManaCost.parse("C")
        assert mc is not None
        assert mc.total_mana_value == 1.0
        assert mc.colorless_mana == 1
        assert mc.generic_mana == 0
        assert mc.color_count == 0

    def test_parse_colorless_with_generic_and_color(self):
        """Matter Reshaper: 2 C — 2 generic + 1 colorless."""
        mc = ManaCost.parse("2 C")
        assert mc is not None
        assert mc.total_mana_value == 3.0
        assert mc.generic_mana == 2
        assert mc.colorless_mana == 1
        assert mc.color_count == 0

    def test_parse_snow_mana(self):
        mc = ManaCost.parse("S")
        assert mc is not None
        assert mc.total_mana_value == 1.0
        assert mc.color_count == 0

    def test_parse_no_cost_returns_none(self):
        result = ManaCost.parse("no cost")
        assert result is None

    def test_parse_empty_string_returns_none(self):
        result = ManaCost.parse("")
        assert result is None

    def test_parse_generic_only(self):
        mc = ManaCost.parse("3")
        assert mc is not None
        assert mc.total_mana_value == 3.0
        assert mc.generic_mana == 3
        assert mc.color_count == 0

    def test_parse_two_or_colored_hybrid(self):
        mc = ManaCost.parse("W2")
        assert mc is not None
        assert mc.has_hybrid is True
        assert mc.total_mana_value == 2.0
        assert mc.w >= 1

    def test_parse_zero_generic(self):
        mc = ManaCost.parse("0")
        assert mc is not None
        assert mc.total_mana_value == 0.0
        assert mc.generic_mana == 0

    def test_parse_double_x(self):
        mc = ManaCost.parse("X X")
        assert mc is not None
        assert mc.has_x is True
        assert mc.total_mana_value == 0.0

    def test_frozen(self):
        mc = ManaCost.parse("R")
        assert mc is not None
        with pytest.raises(AttributeError):
            mc.r = 5


class TestSlashedAndCompactShards:
    """A shard reads the same with the converted text's slashes (``parse_braces``
    keeps them: ``{W/U}`` -> ``W/U``) as in Forge's compact spelling; mana value
    by CR 202.3 (a hybrid symbol's largest component, a Phyrexian symbol 1)."""

    #: shards -> (mana value, generic, colours, has_hybrid, has_phyrexian)
    @pytest.mark.parametrize(("shards", "expected"), [
        ("2 W/U W/U", (4.0, 2, "WU", True, False)),
        ("2 WU WU", (4.0, 2, "WU", True, False)),
        ("2/W 2/W 2/W", (6.0, 0, "W", True, False)),
        ("2W 2W 2W", (6.0, 0, "W", True, False)),       # Forge's two-generic hybrid
        ("W2", (2.0, 0, "W", True, False)),
        ("1 W/P W/P", (3.0, 1, "W", False, True)),
        ("1 G G/W/P W", (4.0, 1, "WG", True, True)),     # hybrid Phyrexian
        ("1 G GWP W", (4.0, 1, "WG", True, True)),
        ("C/W C/U C/B C/R C/G", (5.0, 0, "WUBRG", True, False)),  # colourless hybrid
        ("X G/U G/U", (2.0, 0, "UG", True, False)),
    ])
    def test_value_colours_and_kind(self, shards, expected):
        mc = ManaCost.parse(shards)
        colours = "".join(c for c in "WUBRG" if getattr(mc, c.lower()))
        got = (mc.total_mana_value, mc.generic_mana, colours, mc.has_hybrid, mc.has_phyrexian)
        assert got == expected
        assert mc.color_count == len(colours)

    def test_a_hybrid_marks_its_colours_present_without_counting_them(self):
        mc = ManaCost.parse("W/U W/U")
        assert (mc.w, mc.u, mc.total_mana_value) == (1, 1, 2.0)


class TestBraceNotation:
    """``ManaCost.parse_braces`` and ``cost_colours`` read the converted cards'
    ``mana cost:`` value. Pinned rows from the equivalence table over every
    mana-cost line of a converted tree (scripts review B4)."""

    @pytest.mark.parametrize(("cost", "colours"), [
        ("{R}", "R"),
        ("{1}{G}", "G"),
        ("{2}{U}{U}", "U"),
        ("{W/U}", "WU"),                          # hybrid: each colour
        ("{2}{W/B}{U}", "WUB"),                   # hybrid beside a coloured pip
        ("{W/P}", "W"),                           # Phyrexian
        ("{W}{U}{B/P}{R}{G}", "WUBRG"),
        ("{2/W}", "W"),                           # two-generic hybrid
        ("{1}{G}{G/W/P}{W}", "WG"),               # hybrid Phyrexian
        ("{C/W}{C/U}{C/B}{C/R}{C/G}", "WUBRG"),   # colourless hybrid
        ("{X}{G/U}{G/U}", "UG"),
        ("{2}", ""), ("{C}", ""), ("{S}", ""), ("{X}", ""), ("{0}", ""),
        ("", ""), (None, ""),
    ])
    def test_cost_colours(self, cost, colours):
        assert cost_colours(cost) == frozenset(colours)

    @pytest.mark.parametrize(("cost", "value"), [
        ("{2}{R}{R}", 4), ("{X}{R}", 1), ("{2/W}{2/W}{2/W}", 6), ("{1}{2/U}{2/R}", 5),
        ("{2}{W/U}", 3), ("{1}{B/P}{B/P}", 3), ("{2}{R}{R/G/P}{G}", 5),
        ("{C/W}{C/U}{C/B}{C/R}{C/G}", 5), ("{S}", 1), ("{C}", 1), ("{10}", 10),
    ])
    def test_mana_value(self, cost, value):
        assert ManaCost.parse_braces(cost).total_mana_value == value

    def test_no_cost_is_none(self):
        assert ManaCost.parse_braces("") is None
        assert ManaCost.parse_braces(None) is None

    def test_a_lands_no_cost_in_braces_is_none(self):
        """An altered land's ``no cost`` line, wrapped symbol by symbol."""
        assert ManaCost.parse_braces("{no}{cost}") is None

    def test_symbols_in_order(self):
        assert mana_cost_symbols("{2}{W/U}{X}") == ["2", "W/U", "X"]
