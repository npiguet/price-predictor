"""The converted cards of a directory, joined to their card prices and printing data.

Two views over the same inputs (:class:`CardDataPaths`):

* ``load_parsed_cards`` — fully parses each ``.txt`` into a :class:`Card`
  and attaches its :class:`PrintingData`. Used by the sklearn pipeline.
* ``load_training_samples`` — keeps the raw card text and bundles it into
  :class:`TrainingSample`. Used by the transformer pipeline, which feeds the
  raw text through its own tokenizer.

Both functions skip files that fail to parse, lack a name, or whose name
can't be resolved against the price map. They share the same
:class:`CardNameResolver`-based join.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

from cards.domain.converted_card import Card, ConvertedCardText
from cards.domain.printing_data import PrintingData
from cards.infrastructure.converted_card_files import parse_converted_cards
from price_predictor.domain.card_name_resolver import CardNameResolver
from price_predictor.infrastructure.mtgjson_loader import build_printing_data_map

__all__ = ["CardDataPaths", "TrainingSample", "load_parsed_cards", "load_training_samples"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CardDataPaths:
    """Where a train or evaluate run reads its cards: the converted-card directory,
    the MTGJSON card prices and the MTGJSON printings."""

    output_dir: Path
    prices_path: Path
    printings_path: Path


@dataclass(frozen=True)
class TrainingSample:
    """A single transformer training/evaluation row.

    ``text`` is the converted card's text (without the ``name:`` line being
    stripped — the tokenizer handles that). ``printing_data`` is fed into the model
    beside the token sequence.
    """

    name: str
    text: str
    price_eur: float
    printing_data: PrintingData


@dataclass(frozen=True)
class ParsedCardDataset:
    """A list of parsed, price-joined cards plus per-reason skip counters."""

    cards: list[Card]
    prices: list[float]
    skipped_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def total_skipped(self) -> int:
        return sum(self.skipped_reasons.values())


def _resolver(cards: CardDataPaths) -> CardNameResolver:
    printing_data_map, price_map = build_printing_data_map(
        cards.printings_path, cards.prices_path,
    )
    return CardNameResolver(price_map, printing_data_map)


def load_parsed_cards(cards: CardDataPaths) -> ParsedCardDataset:
    """Parse the converted cards and attach their card price + printing data.

    Skip reasons are reported under ``parse_error`` (file failed to parse) and
    ``no_printings_match`` (parsed but no card price/printing data found).
    """
    resolver = _resolver(cards)
    parsed, parse_errors = parse_converted_cards(cards.output_dir)
    logger.info("Parsed %d cards (%d parse errors)", len(parsed), len(parse_errors))

    priced_cards: list[Card] = []
    prices: list[float] = []
    skipped_reasons: dict[str, int] = {
        "parse_error": len(parse_errors),
        "no_printings_match": 0,
    }

    for card in parsed:
        resolved = resolver.resolve(card.name)
        if resolved is None:
            skipped_reasons["no_printings_match"] += 1
            continue
        priced_cards.append(replace(card, printing_data=resolved.printing_data))
        prices.append(resolved.price_eur)

    logger.info(
        "Joined %d cards to prices (skipped %d total)",
        len(priced_cards), sum(skipped_reasons.values()),
    )
    return ParsedCardDataset(
        cards=priced_cards, prices=prices, skipped_reasons=skipped_reasons,
    )


def load_training_samples(cards: CardDataPaths) -> list[TrainingSample]:
    """A :class:`TrainingSample` for every converted card with a price.

    Files that fail to read, lack a ``name:`` line, or whose name can't be
    resolved are silently skipped (read failures and missing names are
    logged in aggregate).
    """
    resolver = _resolver(cards)
    samples: list[TrainingSample] = []
    unreadable_or_unnamed = 0

    for txt_file in sorted(cards.output_dir.rglob("*.txt")):
        try:
            text = txt_file.read_text(encoding="utf-8")
        except OSError:
            unreadable_or_unnamed += 1
            continue

        card_name = ConvertedCardText(text).name()
        if not card_name:
            unreadable_or_unnamed += 1
            continue

        resolved = resolver.resolve(card_name)
        if resolved is None:
            continue

        samples.append(TrainingSample(
            name=card_name,
            text=text,
            price_eur=resolved.price_eur,
            printing_data=resolved.printing_data,
        ))

    if unreadable_or_unnamed > 0:
        logger.info(
            "Skipped %d text files (unreadable or missing name)",
            unreadable_or_unnamed,
        )
    return samples
