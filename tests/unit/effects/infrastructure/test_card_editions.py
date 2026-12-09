"""Reading Forge's editions folder into the excluded cards (``card_editions``)."""

from __future__ import annotations

import pytest

from effects.infrastructure.card_editions import read_excluded_cards


def _write(folder, name: str, edition_type: str, *cards: str) -> None:
    rows = "".join(f"{n} C {card}\n" for n, card in enumerate(cards, start=1))
    (folder / f"{name}.txt").write_text(
        f"[metadata]\nCode={name}\nType={edition_type}\n\n[cards]\n{rows}", encoding="utf-8")


def test_every_edition_file_of_the_folder_is_read(tmp_path):
    _write(tmp_path, "Alchemy", "Online", "Oracle of the Alpha", "Lightning Bolt")
    _write(tmp_path, "Core", "Core", "Lightning Bolt")
    _write(tmp_path, "Unglued", "Funny", "Chicken a la King")
    excluded = read_excluded_cards(tmp_path)
    assert excluded.names == frozenset({"oracle of the alpha", "chicken a la king"})


def test_a_missing_folder_is_refused_naming_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere"):
        read_excluded_cards(tmp_path / "nowhere")


def test_a_folder_holding_no_edition_file_is_refused(tmp_path):
    """A wrong folder would otherwise exclude nothing, without a word."""
    (tmp_path / "notes.md").write_text("no editions here", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no edition file"):
        read_excluded_cards(tmp_path)
