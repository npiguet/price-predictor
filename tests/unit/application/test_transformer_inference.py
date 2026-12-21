"""Tests for the shared transformer inference helpers."""

from __future__ import annotations

import math

import torch
from torch import nn

from price_predictor.application.transformer_inference import (
    PriceTransformerPredictor,
    predict_batch,
    shifted_log_to_eur,
)
from price_predictor.domain.entities import TransformerConfig
from price_predictor.domain.tokenizer import MtgTokenizer
from price_predictor.domain.value_objects import PrintingData
from price_predictor.infrastructure.transformer_dataset import TransformerTrainingDataset


def _make_tokenizer() -> MtgTokenizer:
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for i, tok in enumerate(["name", "card", "test", "creature", "instant"], start=2):
        vocab[tok] = i
    return MtgTokenizer(vocab)


def _make_config() -> TransformerConfig:
    return TransformerConfig(
        d_model=16, n_layers=1, n_heads=2, ff_dim=32,
        max_seq_len=16, vocab_size=64, dropout=0.0,
    )


class _ConstantModel(nn.Module):
    """Model that always returns a fixed shifted-log prediction per batch row."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self._param = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        printing_data_vector: torch.Tensor,
    ) -> torch.Tensor:
        return torch.full((input_ids.size(0),), self.value) + self._param


class TestShiftedLogToEur:
    def test_inverts_shifted_log_transform(self):
        for price in [0.10, 1.0, 25.0, 100.0]:
            shifted = math.log(price + 2.0)
            assert abs(shifted_log_to_eur(shifted, log_offset=2.0) - price) < 1e-9

    def test_clamps_negative_to_zero(self):
        # exp(0) - 5 = -4 → clamped
        assert shifted_log_to_eur(0.0, log_offset=5.0) == 0.0


def _predict_shifted_log(model_output: float, printing_data: PrintingData | None) -> float:
    """The shifted-log prediction of a model that always outputs *model_output*."""
    predictor = PriceTransformerPredictor(
        _ConstantModel(value=model_output), _make_config(), _make_tokenizer(),
    )
    return predictor.predict_shifted_log("name: test card", printing_data)


class TestPredictShiftedLog:
    def test_returns_model_output_value(self):
        assert abs(_predict_shifted_log(1.5, None) - 1.5) < 1e-6

    def test_uses_defaults_when_printing_data_none(self):
        """No printing_data should not raise — it's filled with defaults."""
        _predict_shifted_log(0.0, None)

    def test_accepts_explicit_printing_data(self):
        pd = PrintingData(rarity="mythic", printings_count=2, cheapest_printing_year=2020)
        assert abs(_predict_shifted_log(2.0, pd) - 2.0) < 1e-6


class TestPredictBatch:
    def test_returns_predictions_and_targets_in_dataset_order(self):
        model = _ConstantModel(value=0.42)
        tok = _make_tokenizer()
        from price_predictor.application.training_sample import TrainingSample

        pd = PrintingData.defaults()
        samples = [
            TrainingSample("Card A", "name: card a", 1.0, pd),
            TrainingSample("Card B", "name: card b", 5.0, pd),
            TrainingSample("Card C", "name: card c", 25.0, pd),
        ]
        dataset = TransformerTrainingDataset(
            samples, max_seq_len=16, tokenizer=tok, log_offset=2.0,
        )

        preds, targets = predict_batch(model, dataset, torch.device("cpu"))

        assert preds.shape == (3,)
        assert targets.shape == (3,)
        for value in preds:
            assert abs(float(value) - 0.42) < 1e-6
        for actual, sample in zip(targets, samples):
            assert abs(float(actual) - math.log(sample.price_eur + 2.0)) < 1e-6
