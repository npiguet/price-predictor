"""Forge's editions folder read into the cards no sealed pool deals
(:mod:`effects.domain.card_printings`)."""

from __future__ import annotations

from pathlib import Path

from effects.domain.card_printings import ExcludedCards, parse_edition


def read_excluded_cards(editions_path: Path) -> ExcludedCards:
    """The excluded cards of every edition file (``*.txt``) directly under
    ``editions_path``, Forge's ``forge-gui/res/editions``.

    A folder that does not exist, or holds no edition file, raises
    ``FileNotFoundError`` naming it: read as no editions, it would exclude
    nothing without a word.
    """
    folder = Path(editions_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"no Forge editions folder at {folder}")
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            f"{folder} holds no edition file (*.txt): pass Forge's "
            "forge-gui/res/editions folder")
    return ExcludedCards.of(parse_edition(path.read_text(encoding="utf-8")) for path in files)
