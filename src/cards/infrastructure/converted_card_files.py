"""Read a converted tree from disk into Cards."""

from __future__ import annotations

import logging
from pathlib import Path

from cards.domain.converted_card import Card, ConvertedCardText, parse_converted_text

__all__ = ["parse_converted_cards", "parse_converted_file"]

logger = logging.getLogger(__name__)


def parse_converted_file(path: Path) -> Card | None:
    """Parse a single converted card text file into a Card entity.

    Returns None if the file cannot be read or parsed.
    """
    try:
        converted = ConvertedCardText.from_file(path)
    except OSError as e:
        logger.warning("Failed to read %s: %s", path, e)
        return None

    try:
        return parse_converted_text(converted)
    except (ValueError, TypeError) as e:
        logger.warning("Failed to parse %s: %s", path, e)
        return None


def _converted_files(cards_dir: Path) -> list[Path]:
    """Every .txt file under *cards_dir*, sorted.

    Raises ValueError if *cards_dir* does not exist or contains no .txt files.
    """
    if not cards_dir.exists():
        raise ValueError(f"Cards directory does not exist: {cards_dir}")
    txt_files = sorted(cards_dir.rglob("*.txt"))
    if not txt_files:
        raise ValueError(f"No .txt files found in: {cards_dir}")
    return txt_files


def parse_converted_cards(
    cards_dir: Path,
) -> tuple[list[Card], list[str]]:
    """Parse all converted card .txt files in a directory tree.

    The directory is expected to contain sub-folders organised by first letter.
    Returns ``(cards, errors)`` where *errors* is a list of error messages.

    Raises ValueError if *cards_dir* does not exist or contains no .txt files.
    """
    txt_files = _converted_files(cards_dir)
    cards: list[Card] = []
    errors: list[str] = []

    logger.info("Parsing converted card texts...")
    processed = 0
    for txt_file in txt_files:
        card = parse_converted_file(txt_file)
        if card is not None:
            cards.append(card)
        else:
            errors.append(f"Failed to parse: {txt_file}")
        processed += 1
        if processed % 5000 == 0:
            logger.info("Parsing converted cards... %d parsed", processed)

    logger.info("Parsed %d cards total, %d errors", len(cards), len(errors))
    return cards, errors
