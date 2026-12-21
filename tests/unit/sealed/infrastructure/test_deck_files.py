"""The pools and generated-decks files: read_pools, read_generated_decks and the deck label."""

from __future__ import annotations

import argparse

import pytest

from sealed.domain.deck import SealedPool
from sealed.infrastructure.corpus_files import deck_label, read_generated_decks, read_pools


class TestParsePools:
    def test_parses_single_pool(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("MH3;Card A|Card B|Card C\n", encoding="utf-8")
        assert read_pools(f) == [SealedPool("MH3", ["Card A", "Card B", "Card C"])]

    def test_parses_multiple_pools_with_different_set_codes(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text(
            "MH3;Flare of Denial|Wight of the Reliquary\n"
            "BLB;Moonrise Cleric|Bark-Knuckle Boxer\n",
            encoding="utf-8",
        )
        assert read_pools(f) == [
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
        result = read_pools(f)
        assert len(result) == 2
        assert result[0].set_code == "MH3"
        assert result[1].set_code == "BLB"

    def test_pool_with_one_card(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("MH3;OnlyCard\n", encoding="utf-8")
        assert read_pools(f) == [SealedPool("MH3", ["OnlyCard"])]

    def test_raises_on_missing_separator(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("Card A|Card B|Card C\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing ';'"):
            read_pools(f)

    def test_empty_file_returns_empty_list(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("", encoding="utf-8")
        assert read_pools(f) == []


class TestLimit:
    """``limit`` reads the head of a file and never the lines after it."""

    def test_parse_pools_stops_after_limit_pools(self, tmp_path):
        f = tmp_path / "pools.txt"
        f.write_text("\nMH3;A|B\n\nBLB;C\nno separator here\n", encoding="utf-8")
        assert read_pools(f, limit=2) == [SealedPool("MH3", ["A", "B"]), SealedPool("BLB", ["C"])]
        with pytest.raises(ValueError, match="separator"):
            read_pools(f)

    def test_read_generated_decks_stops_after_limit_decks(self, tmp_path):
        f = tmp_path / "decks.txt"
        f.write_text("gen-1;MH3;A|B\ngen-2;BLB;C\nbroken\n", encoding="utf-8")
        (deck,) = read_generated_decks(f, limit=1)
        assert (deck.label, deck.set_code, deck.cards) == ("gen-1", "MH3", ("A", "B"))
        assert len(read_generated_decks(f, limit=2)) == 2
        with pytest.raises(ValueError, match="label/set-code"):
            read_generated_decks(f)


class TestDeckLabel:
    """``--label`` is a non-empty string with no ';', '|', or whitespace."""

    def test_alphanum_hyphen_accepted(self):
        assert deck_label("gen-2") == "gen-2"
        assert deck_label("gen-3-experimental") == "gen-3-experimental"
        assert deck_label("forge-best") == "forge-best"
        assert deck_label("a") == "a"

    def test_empty_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
            deck_label("")

    def test_semicolon_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="';' or '\\|'"):
            deck_label("has;semi")

    def test_pipe_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="';' or '\\|'"):
            deck_label("has|pipe")

    def test_whitespace_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="whitespace"):
            deck_label("has space")

    def test_tab_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="whitespace"):
            deck_label("has\ttab")


class TestGeneratedDeckRule:
    """A steered deck's fourth column is the rule it is aimed at, as the
    connector's ``GeneratedDecksIndex.GeneratedDeck.parse`` reads it: never part
    of the last card's name."""

    def _read(self, tmp_path, line: str):
        path = tmp_path / "decks.txt"
        path.write_text(line + "\n", encoding="utf-8")
        (deck,) = read_generated_decks(path)
        return deck

    def test_a_fourth_column_is_the_decks_rule(self, tmp_path):
        deck = self._read(tmp_path, "altered-card;COVERAGE;a|b;702.2b")
        assert deck.cards == ("a", "b")
        assert deck.rule == "702.2b"

    def test_a_deck_without_one_has_no_rule(self, tmp_path):
        assert self._read(tmp_path, "gen-2;MH3;a|b").rule is None

    def test_an_empty_fourth_column_is_no_rule(self, tmp_path):
        deck = self._read(tmp_path, "altered-card;COVERAGE;a|b;")
        assert deck.cards == ("a", "b")
        assert deck.rule is None
