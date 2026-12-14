"""Forge's editions folder and card scripts read into the excluded cards
(:mod:`effects.domain.card_printings`)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from effects.domain.card_printings import ExcludedCards, parse_edition


def read_excluded_cards(editions_path: Path, cards_path: Path) -> ExcludedCards:
    """The excluded cards of every edition file (``*.txt``) directly under
    ``editions_path``, Forge's ``forge-gui/res/editions``, and of every card
    script under ``cards_path``, its ``forge-gui/res/cardsfolder``.

    A folder that does not exist, or holds no ``.txt`` file, raises
    ``FileNotFoundError`` naming it: read as none, it would exclude nothing
    without a word.
    """
    editions = _files(Path(editions_path), "*.txt", "Forge editions folder", "edition file")
    scripts = _files(Path(cards_path), "**/*.txt", "Forge card-script folder", "card script")
    return ExcludedCards.of(
        (parse_edition(path.read_text(encoding="utf-8")) for path in editions),
        _texts(scripts),
    )


def _files(folder: Path, pattern: str, what: str, holds: str) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"no {what} at {folder}")
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"{folder} holds no {holds} (*.txt): pass Forge's own")
    return files


def _texts(paths: list[Path]) -> Iterator[str]:
    for path in paths:
        yield path.read_text(encoding="utf-8", errors="replace")
