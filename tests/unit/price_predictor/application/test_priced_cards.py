"""Tests for the shared converted-card dataset loaders."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from cards.domain.printing_data import PrintingData
from price_predictor.application import priced_cards
from price_predictor.application.priced_cards import (
    CardDataPaths,
    ParsedCardDataset,
    TrainingSample,
    load_parsed_cards,
    load_training_samples,
)

Joined = Callable[..., CardDataPaths]


@pytest.fixture
def joined(monkeypatch) -> Joined:
    """The paths of a cards directory whose MTGJSON dumps hold the given card
    prices and printing data (what reads the dumps is ``test_mtgjson_loader.py``'s)."""
    def paths(cards_dir: Path, prices: dict, printing_data: dict | None = None) -> CardDataPaths:
        monkeypatch.setattr(
            priced_cards, "build_printing_data_map",
            lambda _printings, _prices: (printing_data or {}, prices),
        )
        return CardDataPaths(cards_dir, prices_path=Path("prices"), printings_path=Path("cards"))

    return paths


def _write_card(cards_dir: Path, filename: str, body: str) -> None:
    cards_dir.mkdir(parents=True, exist_ok=True)
    (cards_dir / filename).write_text(body, encoding="utf-8")


class TestLoadTrainingSamples:
    def test_returns_printing_data_from_printing_data_map(self, joined: Joined, tmp_path: Path):
        cards_dir = tmp_path / "cards"
        _write_card(
            cards_dir, "test_card.txt",
            "name: Test Card\nmana cost: {1}{G}\ntypes: creature\npower toughness: 2/2\n",
        )

        expected_pd = PrintingData(
            is_reserved=True, rarity="rare", printings_count=5,
            cheapest_printing_year=2021, legalities=["commander", "modern", "legacy"],
        )
        samples = load_training_samples(
            joined(cards_dir, {"Test Card": 1.50}, {"Test Card": expected_pd}),
        )

        assert len(samples) == 1
        sample = samples[0]
        assert isinstance(sample, TrainingSample)
        assert sample.name == "Test Card"
        assert sample.price_eur == 1.50
        assert sample.printing_data is expected_pd

    def test_a_card_without_printing_data_uses_defaults(self, joined: Joined, tmp_path: Path):
        cards_dir = tmp_path / "cards"
        _write_card(
            cards_dir, "plain_card.txt",
            "name: Plain Card\nmana cost: {R}\ntypes: instant\n",
        )

        samples = load_training_samples(
            joined(cards_dir, {"Plain Card": 2.00}),
        )

        assert len(samples) == 1
        defaults = PrintingData.defaults()
        assert samples[0].printing_data.rarity == defaults.rarity
        assert samples[0].printing_data.printings_count == defaults.printings_count

    def test_text_is_raw_unmodified(self, joined: Joined, tmp_path: Path):
        """The raw card text is returned untouched — no printing-data lines injected."""
        cards_dir = tmp_path / "cards"
        body = "name: Test Card\nmana cost: {1}{G}\ntypes: creature\n"
        _write_card(cards_dir, "test_card.txt", body)

        samples = load_training_samples(
            joined(
                cards_dir, {"Test Card": 1.50},
                {"Test Card": PrintingData(cheapest_printing_year=2021)},
            ),
        )
        text = samples[0].text
        assert "reserved:" not in text
        assert "rarity:" not in text
        assert "printings:" not in text
        assert "legalities:" not in text
        assert text == body

    def test_unknown_names_are_skipped(self, joined: Joined, tmp_path: Path):
        cards_dir = tmp_path / "cards"
        _write_card(cards_dir, "a.txt", "name: Known\ntypes: creature\n")
        _write_card(cards_dir, "b.txt", "name: Unknown\ntypes: creature\n")

        samples = load_training_samples(
            joined(cards_dir, {"Known": 1.0}),
        )
        assert [s.name for s in samples] == ["Known"]


class TestLoadParsedCards:
    def test_attaches_printing_data_to_cards(self, joined: Joined, tmp_path: Path):
        cards_dir = tmp_path / "cards"
        _write_card(
            cards_dir, "test_card.txt",
            "name: Test Card\nmana cost: {1}{G}\ntypes: creature\npower toughness: 2/2\n",
        )

        pd = PrintingData(rarity="mythic", printings_count=3, cheapest_printing_year=2020)
        dataset = load_parsed_cards(
            joined(cards_dir, {"Test Card": 1.50}, {"Test Card": pd}),
        )

        assert isinstance(dataset, ParsedCardDataset)
        assert len(dataset.cards) == 1
        assert dataset.cards[0].printing_data is pd
        assert dataset.prices == [1.50]

    def test_records_skip_reasons(self, joined: Joined, tmp_path: Path):
        cards_dir = tmp_path / "cards"
        _write_card(cards_dir, "ok.txt", "name: Known\ntypes: creature\n")
        _write_card(cards_dir, "missing.txt", "name: Missing\ntypes: creature\n")

        dataset = load_parsed_cards(
            joined(cards_dir, {"Known": 1.0}),
        )
        assert dataset.skipped_reasons["no_printings_match"] == 1
        assert dataset.skipped_reasons["parse_error"] == 0
        assert dataset.total_skipped == 1

    def test_raises_when_directory_missing(self, joined: Joined, tmp_path: Path):
        with pytest.raises(ValueError, match="does not exist"):
            load_parsed_cards(joined(tmp_path / "nope", {}))
