"""Tests for a loaded price transformer: the price it gives one card."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from cards.domain.printing_data import PrintingData
from cards.domain.tokenizer import MtgTokenizer
from price_predictor.application.price_transformer import PriceTransformerPredictor
from price_predictor.domain.price_model import PriceEstimate, TransformerConfig
from price_predictor.infrastructure.price_transformer import (
    CardPriceTransformerModel,
    save_model,
)

_CONFIG = TransformerConfig(
    d_model=16, n_layers=1, n_heads=2, ff_dim=32, max_seq_len=32, vocab_size=100, dropout=0.0,
)
_TOKENIZER = MtgTokenizer(
    {"[PAD]": 0, "[UNK]": 1, "flying": 2, "creature": 3, "instant": 4, "cardname": 5},
)
_LONG_TEXT = "Whenever a creature enters the battlefield under your control, " * 200


class _ConstantModel(nn.Module):
    """A network whose shifted-log output is always *value*, keeping its last input."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))
        self.inputs: tuple[torch.Tensor, ...] = ()

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        self.inputs = inputs
        return self.value.expand(1)


def _constant(value: float, tokenizer: MtgTokenizer | None = _TOKENIZER):
    return PriceTransformerPredictor(_ConstantModel(value), _CONFIG, "v", tokenizer)


@pytest.fixture
def saved(tmp_path) -> tuple[str, Path]:
    """A tiny model saved in its directory, and its version."""
    version, _path = save_model(CardPriceTransformerModel(_CONFIG), _CONFIG, tmp_path)
    return version, tmp_path


@pytest.mark.parametrize("text", [
    pytest.param("Lightning Bolt R Instant", id="card_text"),
    pytest.param("X", id="short_text"),
    pytest.param(_LONG_TEXT, id="long_text"),
])
def test_a_saved_model_gives_a_price_named_for_its_training_run(saved, text):
    version, model_dir = saved

    estimate = PriceTransformerPredictor.load(model_dir, _TOKENIZER).estimate(text)

    assert isinstance(estimate, PriceEstimate)
    assert estimate.predicted_price_eur >= 0
    assert estimate.model_version == version


def test_no_saved_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PriceTransformerPredictor.load(tmp_path, _TOKENIZER)


@pytest.mark.parametrize(("shifted_log", "price"), [
    (math.log(5.0 + 2), 5.0),
    (math.log(0.10 + 2), 0.10),
    (-10.0, 0.0),  # exp(-10) - 2 is negative: clamped
])
def test_the_price_inverts_the_shifted_log(shifted_log, price):
    assert _constant(shifted_log).estimate("flying creature").predicted_price_eur == price


def test_the_network_reads_the_tokens_and_the_printing_data():
    predictor = _constant(1.0)
    mythic = PrintingData(rarity="mythic", printings_count=2, cheapest_printing_year=2020)

    predictor.estimate("name: X\nmana cost: {R}\nflying creature", mythic)
    tokens, _mask, printings = predictor.model.inputs
    predictor.estimate("name: X\nmana cost: {R}\ninstant")
    other_tokens, _mask, default_printings = predictor.model.inputs

    assert {2, 3} <= set(tokens[0].tolist())
    assert 4 in other_tokens[0].tolist()
    assert not torch.equal(printings, default_printings)


def test_without_a_tokenizer_every_estimate_is_refused():
    with pytest.raises(RuntimeError, match="Tokenizer not loaded"):
        _constant(1.0, tokenizer=None).estimate("flying creature")
