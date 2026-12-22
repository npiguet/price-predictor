"""The pools and generated-decks files: read_pools, read_generated_decks and the deck label."""

from __future__ import annotations

import argparse

import pytest

from sealed.domain.deck import SealedPool
from sealed.infrastructure.corpus_files import (
    GeneratedDecksWriter,
    deck_label,
    read_generated_decks,
    read_pools,
)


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


class TestGeneratedDecksWriter:
    def _decks(self, path):
        return [(d.label, d.set_code, d.cards, d.rule) for d in read_generated_decks(path)]

    def test_what_it_writes_the_reader_reads_back(self, tmp_path):
        path = tmp_path / "run" / "decks.txt"
        with GeneratedDecksWriter(path, "gen-2") as decks:
            decks.write("MH3", ["a", "b"])
            decks.write("COVERAGE", ("c",), rule="702.2b")
            decks.write("BLB", ["d"], rule="")
        assert path.read_text(encoding="utf-8") == (
            "gen-2;MH3;a|b\ngen-2;COVERAGE;c;702.2b\ngen-2;BLB;d\n"
        )
        assert self._decks(path) == [
            ("gen-2", "MH3", ("a", "b"), None),
            ("gen-2", "COVERAGE", ("c",), "702.2b"),
            ("gen-2", "BLB", ("d",), None),
        ]

    def test_a_fresh_writer_replaces_the_file(self, tmp_path):
        path = tmp_path / "decks.txt"
        path.write_text("old;X;z\n", encoding="utf-8")
        writer = GeneratedDecksWriter(path, "gen-2")
        assert writer.already_written == 0
        with writer as decks:
            decks.write("MH3", ["a"])
        assert path.read_text(encoding="utf-8") == "gen-2;MH3;a\n"

    def test_no_deck_leaves_an_empty_file(self, tmp_path):
        path = tmp_path / "decks.txt"
        with GeneratedDecksWriter(path, "gen-2"):
            pass
        assert path.read_text(encoding="utf-8") == ""

    def test_a_resuming_writer_keeps_the_complete_lines_and_appends(self, tmp_path):
        path = tmp_path / "decks.txt"
        path.write_bytes(b"gen-2;MH3;a\ngen-2;BLB;b\ngen-2;FDN;c|")
        writer = GeneratedDecksWriter(path, "gen-2", resume=True)
        assert writer.already_written == 2
        with writer as decks:
            decks.write("FDN", ["c", "d"])
        assert self._decks(path) == [
            ("gen-2", "MH3", ("a",), None),
            ("gen-2", "BLB", ("b",), None),
            ("gen-2", "FDN", ("c", "d"), None),
        ]

    def test_resuming_a_file_that_is_not_there_starts_it(self, tmp_path):
        path = tmp_path / "absent" / "decks.txt"
        writer = GeneratedDecksWriter(path, "gen-2", resume=True)
        assert writer.already_written == 0
        with writer as decks:
            decks.write("MH3", ["a"])
        assert self._decks(path) == [("gen-2", "MH3", ("a",), None)]

    def test_a_deck_is_on_disk_as_soon_as_it_is_written(self, tmp_path):
        path = tmp_path / "decks.txt"
        with GeneratedDecksWriter(path, "gen-2") as decks:
            decks.write("MH3", ["a"])
            assert path.read_text(encoding="utf-8") == "gen-2;MH3;a\n"

    @pytest.mark.parametrize("label", ["", "a;b", "a|b", "a b"])
    def test_a_label_the_line_cannot_hold_is_refused(self, tmp_path, label):
        with pytest.raises(ValueError, match="--label must"):
            GeneratedDecksWriter(tmp_path / "decks.txt", label)


class TestGeneratedDecksFixture:
    """Verify the shared fixture round-trips correctly through parsing."""

    def test_fixture_yields_three_decks(self, synthetic_generated_decks_file):
        decks = read_generated_decks(synthetic_generated_decks_file)
        assert len(decks) == 3
        for deck in decks:
            assert deck.label == "gen-test"
            assert deck.set_code in {"MH3", "BLB"}
            assert len(deck.cards) == 40
