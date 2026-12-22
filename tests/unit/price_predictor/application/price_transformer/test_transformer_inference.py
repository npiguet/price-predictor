"""Tests for the network run over a dataset."""

from __future__ import annotations

import math

import torch
from torch import nn

from cards.domain.printing_data import PrintingData
from cards.domain.tokenizer import MtgTokenizer
from price_predictor.application.price_transformer._inference import predict_batch
from price_predictor.infrastructure.price_transformer import TransformerTrainingDataset


def _make_tokenizer() -> MtgTokenizer:
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for i, tok in enumerate(["name", "card", "test", "creature", "instant"], start=2):
        vocab[tok] = i
    return MtgTokenizer(vocab)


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


class TestPredictBatch:
    def test_returns_predictions_and_targets_in_dataset_order(self):
        model = _ConstantModel(value=0.42)
        tok = _make_tokenizer()
        from price_predictor.application.priced_cards import TrainingSample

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
