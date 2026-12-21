"""Shared fixture data for the application progress-logging tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from price_predictor.application.converted_card_dataset import CardDataPaths


@pytest.fixture
def card_data_paths(fixtures_dir: Path) -> CardDataPaths:
    """The converted-card, price and printing inputs the use cases read."""
    return CardDataPaths(
        output_dir=fixtures_dir / "converted_cards",
        prices_path=fixtures_dir / "allprices_sample.json",
        printings_path=fixtures_dir / "allprintings_sample.json",
    )
