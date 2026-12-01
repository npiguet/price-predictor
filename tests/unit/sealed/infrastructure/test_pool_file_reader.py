"""Unit tests for parse_pools()."""

from __future__ import annotations

import pytest

from sealed.infrastructure.pool_file_reader import SealedPool, parse_generated_decks, parse_pools


class TestParsePools:
    def test_parses_single_pool(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("MH3;Card A|Card B|Card C\n", encoding="utf-8")
        assert parse_pools(f) == [SealedPool("MH3", ["Card A", "Card B", "Card C"])]

    def test_parses_multiple_pools_with_different_set_codes(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text(
            "MH3;Flare of Denial|Wight of the Reliquary\n"
            "BLB;Moonrise Cleric|Bark-Knuckle Boxer\n",
            encoding="utf-8",
        )
        assert parse_pools(f) == [
            SealedPool("MH3", ["Flare of Denial", "Wight of the Reliquary"]),
            SealedPool("BLB", ["Moonrise Cleric", "Bark-Knuckle Boxer"]),
        ]

    def test_skips_blank_lines(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text(
            "MH3;Card A|Card B\n"
            "\n"
            "   \n"
            "BLB;Card C\n",
            encoding="utf-8",
        )
        result = parse_pools(f)
        assert len(result) == 2
        assert result[0].set_code == "MH3"
        assert result[1].set_code == "BLB"

    def test_pool_with_one_card(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("MH3;OnlyCard\n", encoding="utf-8")
        assert parse_pools(f) == [SealedPool("MH3", ["OnlyCard"])]

    def test_raises_on_missing_separator(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("Card A|Card B|Card C\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing ';'"):
            parse_pools(f)

    def test_empty_file_returns_empty_list(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("", encoding="utf-8")
        assert parse_pools(f) == []


class TestLimit:
    """``limit`` reads the head of a file and never the lines after it."""

    def test_parse_pools_stops_after_limit_pools(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("\nMH3;A|B\n\nBLB;C\nno separator here\n", encoding="utf-8")
        assert parse_pools(f, limit=2) == [SealedPool("MH3", ["A", "B"]), SealedPool("BLB", ["C"])]
        with pytest.raises(ValueError, match="separator"):
            parse_pools(f)

    def test_parse_generated_decks_stops_after_limit_decks(self, tmp_path):
        f = tmp_path / "decks.txt"
        f.write_text("gen-1;MH3;A|B\ngen-2;BLB;C\nbroken\n", encoding="utf-8")
        (deck,) = parse_generated_decks(f, limit=1)
        assert (deck.label, deck.set_code, deck.cards) == ("gen-1", "MH3", ("A", "B"))
        assert len(parse_generated_decks(f, limit=2)) == 2
        with pytest.raises(ValueError, match="label/set-code"):
            parse_generated_decks(f)
