"""Reading converted cards from disk."""

from __future__ import annotations

from pathlib import Path

import pytest

from cards.infrastructure.converted_card_files import parse_converted_cards, parse_converted_file
from tests.conftest import FIXTURES_DIR

FIXTURES = FIXTURES_DIR / "converted_cards"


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
