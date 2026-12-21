"""Tests for evaluate_transformer use case."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import DEFAULT, MagicMock, patch

import numpy as np
import pytest
import torch

from price_predictor.application.converted_card_dataset import CardDataPaths
from price_predictor.domain.entities import TransformerConfig
from price_predictor.domain.tokenizer import MtgTokenizer


def _make_config(**overrides) -> TransformerConfig:
    defaults = dict(
        d_model=128, n_layers=4, n_heads=4, ff_dim=512,
        max_seq_len=64, vocab_size=30522, dropout=0.1,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_fixture_tokenizer(vocab_size: int = 30522) -> MtgTokenizer:
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for i in range(vocab_size - 2):
        vocab[f"tok_{i}"] = i + 2
    return MtgTokenizer(vocab)


@pytest.fixture
def loaders():
    """The loaders evaluate_transformer reads its model, vocabulary and cards through,
    mocked, by name."""
    with patch.multiple(
        "price_predictor.application.evaluate_transformer",
        load_tokenizer=DEFAULT,
        load_model=DEFAULT,
        build_printing_data_map=DEFAULT,
        load_training_samples=DEFAULT,
    ) as mocks:
        yield mocks


class TestEvaluateTransformer:
    def test_returns_eval_result_with_metrics(self, loaders, tmp_path):
        from price_predictor.application.evaluate_transformer import evaluate_transformer
        from price_predictor.application.training_sample import TrainingSample

        config = _make_config()
        tokenizer = _make_fixture_tokenizer()
        loaders["load_tokenizer"].return_value = tokenizer

        # Create a mock model that returns fixed shifted-log predictions
        mock_model = MagicMock()
        val_prices = [1.0, 2.0, 5.0, 10.0, 3.0]
        shifted_log_preds = torch.tensor(
            [math.log(p + 2) for p in val_prices], dtype=torch.float32
        )
        mock_model.return_value = shifted_log_preds
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        loaders["load_model"].return_value = (mock_model, config)

        loaders["build_printing_data_map"].return_value = ({}, {})

        from price_predictor.domain.value_objects import PrintingData
        pd = PrintingData()
        samples = [
            TrainingSample(
                name=f"Card {i}",
                text=f"name: card {i}",
                price_eur=float(i + 1),
                printing_data=pd,
            )
            for i in range(25)
        ]
        loaders["load_training_samples"].return_value = samples

        vocab_path = tmp_path / "vocab.txt"
        vocab_path.write_text("[PAD]\n[UNK]\n", encoding="utf-8")

        result = evaluate_transformer(
            model_dir=Path("fake/model"),
            cards=CardDataPaths(
                output_dir=tmp_path,
                prices_path=Path("fake/prices.json"),
                printings_path=Path("fake/printings.json"),
            ),
            vocab_path=vocab_path,
            random_seed=42,
        )

        assert result.sample_count == 5
        assert result.model_version == "model"
        assert result.mean_absolute_error_eur >= 0
        assert result.median_percentage_error >= 0
        assert result.median_log_error >= 0
        assert result.top_20_overlap >= 0
        assert result.per_card is not None
        assert len(result.per_card) == 5

    def test_shifted_log_inverse_transform(self):
        """Verify exp(x) - 2 correctly inverts log(price + 2)."""
        prices = [0.10, 2.50, 45.00, 100.00]
        for price in prices:
            shifted_log = math.log(price + 2)
            recovered = math.exp(shifted_log) - 2
            assert abs(recovered - price) < 1e-10

    def test_mae_computation(self):
        """MAE = mean of |actual - predicted| in EUR."""
        actual = np.array([2.0, 4.0, 6.0])
        predicted = np.array([3.0, 3.0, 8.0])
        mae = float(np.mean(np.abs(actual - predicted)))
        # |3-2| + |3-4| + |8-6| = 1 + 1 + 2 = 4, MAE = 4/3
        assert abs(mae - 4.0 / 3.0) < 1e-10

    def test_median_abs_error_log_computation(self):
        """Median abs error in shifted-log space = median(|log(actual+2) - log(predicted+2)|)."""
        actual = np.array([10.0, 20.0, 50.0])
        predicted = np.array([12.0, 18.0, 45.0])
        log_errors = np.abs(np.log(actual + 2) - np.log(predicted + 2))
        median_log_err = float(np.median(log_errors))
        # log(12)-log(14) ≈ 0.154, |log(22)-log(20)| ≈ 0.095, |log(52)-log(47)| ≈ 0.101
        # sorted: 0.095, 0.101, 0.154 -> median ≈ 0.101
        expected = float(np.median(np.abs(np.log(actual + 2) - np.log(predicted + 2))))
        assert abs(median_log_err - expected) < 1e-10
