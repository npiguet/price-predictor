"""Reading Forge's editions folder and card scripts into the excluded cards
(``card_editions``)."""

from __future__ import annotations

import pytest

from effects.infrastructure.card_editions import read_excluded_cards
from tests.unit.effects.file_builders import (
    EDITIONS_FIXTURE,
    FORGE_CARDS_FIXTURE,
    write_edition,
    write_forge_script,
)


@pytest.fixture
def cards(tmp_path):
    folder = tmp_path / "cardsfolder"
    write_forge_script(folder, "Grizzly Bears", "A:SP$ PermanentCreature")
    return folder


def test_every_edition_file_of_the_folder_is_read(tmp_path, cards):
    editions = tmp_path / "editions"
    write_edition(editions, "Alchemy", "Online", "Oracle of the Alpha", "Lightning Bolt")
    write_edition(editions, "Core", "Core", "Lightning Bolt")
    write_edition(editions, "Unglued", "Funny", "Chicken a la King")
    excluded = read_excluded_cards(editions, cards)
    assert excluded.names == frozenset({"oracle of the alpha", "chicken a la king"})


def test_every_script_of_the_cards_folder_that_makes_cards_is_read(tmp_path, cards):
    """Wherever the card tree files it, and whatever its editions."""
    editions = tmp_path / "editions"
    write_edition(editions, "Core", "Core", "Emerald Collector", "Grizzly Bears")
    write_forge_script(cards / "sub", "Emerald Collector",
                       "SVar:DBConjure:DB$ MakeCard | Name$ Emerald | Zone$ Hand")
    assert read_excluded_cards(editions, cards).names == frozenset({"emerald collector"})


@pytest.mark.parametrize("which", ["editions", "cards"])
def test_a_missing_folder_is_refused_naming_it(tmp_path, cards, which):
    folders = {"editions": EDITIONS_FIXTURE, "cards": cards, which: tmp_path / "nowhere"}
    with pytest.raises(FileNotFoundError, match="nowhere"):
        read_excluded_cards(folders["editions"], folders["cards"])


@pytest.mark.parametrize("which", ["editions", "cards"])
def test_a_folder_holding_no_file_is_refused(tmp_path, cards, which):
    """A wrong folder would otherwise exclude nothing, without a word."""
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.md").write_text("nothing here", encoding="utf-8")
    folders = {"editions": EDITIONS_FIXTURE, "cards": cards, which: empty}
    with pytest.raises(FileNotFoundError, match="holds no"):
        read_excluded_cards(folders["editions"], folders["cards"])


def test_the_test_sources_exclude_cards_no_fixture_plays():
    assert read_excluded_cards(EDITIONS_FIXTURE, FORGE_CARDS_FIXTURE).names == frozenset(
        {"oracle of the alpha", "emerald collector"})
