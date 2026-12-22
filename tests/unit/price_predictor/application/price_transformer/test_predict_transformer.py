"""Tests for PredictTransformerUseCase."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from cards.domain.printing_data import PrintingData
from cards.domain.tokenizer import MtgTokenizer
from price_predictor.application.price_transformer._inference import PredictTransformerUseCase
from price_predictor.domain.price_model import PriceEstimate, TransformerConfig
from price_predictor.infrastructure.price_transformer import CardPriceTransformerModel


def _make_config(**overrides) -> TransformerConfig:
    defaults = dict(
        d_model=16, n_layers=1, n_heads=2, ff_dim=32,
        max_seq_len=32, vocab_size=100, dropout=0.0,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_model(config: TransformerConfig) -> CardPriceTransformerModel:
    """Build a real (tiny) model so forward pass works end-to-end."""
    model = CardPriceTransformerModel(config)
    model.eval()
    return model


def _make_tokenizer(vocab_size: int = 100) -> MtgTokenizer:
    """Build a fixture MtgTokenizer."""
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for i in range(vocab_size - 2):
        vocab[f"tok_{i}"] = i + 2
    return MtgTokenizer(vocab)


def _predict(
    mock_load_model: MagicMock, text: str, model_dir: str = "models/transformer", **kwargs,
) -> PriceEstimate:
    """Predict *text*'s price with a real tiny model that the mocked loader hands out."""
    config = _make_config()
    mock_load_model.return_value = (_make_model(config), config)
    tokenizer = _make_tokenizer(config.vocab_size)
    return PredictTransformerUseCase().execute(
        text, Path(model_dir), tokenizer=tokenizer, **kwargs,
    )


def _predict_from_raw_output(mock_load_model: MagicMock, model_output: float) -> PriceEstimate:
    """Predict a price with a stub model whose shifted-log prediction is *model_output*."""
    config = _make_config()
    model = MagicMock()
    model.parameters.return_value = iter([torch.zeros(1)])
    model.eval = MagicMock()
    model.return_value = torch.tensor(model_output)
    mock_load_model.return_value = (model, config)
    tokenizer = _make_tokenizer(config.vocab_size)
    return PredictTransformerUseCase().execute(
        "Test card", Path("models/transformer"), tokenizer=tokenizer,
    )


_LONG_TEXT = "Whenever a creature enters the battlefield under your control, " * 200


class TestPredictTransformerUseCase:
    """Tests for the transformer-based price prediction use case."""

    @pytest.mark.parametrize("text,model_dir", [
        pytest.param("Lightning Bolt R Instant", "models/transformer", id="card_text"),
        pytest.param("X", "models/transformer", id="short_text"),
        pytest.param(_LONG_TEXT, "models/v2", id="long_text"),
    ])
    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_prediction_is_a_non_negative_price_named_for_the_model_directory(
        self, mock_load_model, text, model_dir,
    ):
        result = _predict(mock_load_model, text, model_dir)

        assert isinstance(result, PriceEstimate)
        assert result.predicted_price_eur >= 0
        assert result.model_version == Path(model_dir).name

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_prediction_with_printing_data(self, mock_load_model):
        pd = PrintingData(rarity="mythic", printings_count=1, cheapest_printing_year=2021)
        result = _predict(mock_load_model, "Lightning Bolt R Instant", printing_data=pd)

        assert isinstance(result, PriceEstimate)
        assert result.predicted_price_eur >= 0

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_model_not_found_raises_file_not_found_error(self, mock_load_model):
        mock_load_model.side_effect = FileNotFoundError("Model file not found")
        tokenizer = _make_tokenizer()

        use_case = PredictTransformerUseCase()
        with pytest.raises(FileNotFoundError):
            use_case.execute("Some card text", Path("nonexistent/model"),
                              tokenizer=tokenizer)

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_shifted_log_to_eur_conversion(self, mock_load_model):
        """Verify the shifted-log inverse: exp(pred) - 2, clamped >= 0."""
        # A shifted-log value of log(5 + 2) should convert back to ~5.0 EUR
        target_price = 5.0
        result = _predict_from_raw_output(mock_load_model, math.log(target_price + 2))

        assert abs(result.predicted_price_eur - target_price) < 0.01

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_negative_prediction_clamped_to_zero(self, mock_load_model):
        """If exp(pred) - 2 is negative, the price should be clamped to 0."""
        # A very negative shifted-log prediction results in exp(pred) - 2 < 0
        result = _predict_from_raw_output(mock_load_model, -10.0)

        assert result.predicted_price_eur == 0.0

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_uses_tokenizer_parameter_for_encoding(self, mock_load_model):
        """PredictTransformerUseCase.execute() uses the provided tokenizer, not BertTokenizer."""
        # Should not raise — proves tokenizer parameter is used
        assert _predict(mock_load_model, "flying creature") is not None

    @patch("price_predictor.application.price_transformer._inference.load_model")
    def test_defaults_used_when_no_printing_data(self, mock_load_model):
        """When printing_data is None, PrintingData.defaults() is used (no crash)."""
        result = _predict(mock_load_model, "flying creature", printing_data=None)
        assert result is not None
        assert result.predicted_price_eur >= 0
