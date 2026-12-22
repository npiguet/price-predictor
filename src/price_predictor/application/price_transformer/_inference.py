"""A loaded price transformer pricing one card, and its network run over a dataset."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cards.domain.printing_data import PrintingData
from cards.domain.tokenizer import MtgTokenizer
from price_predictor.domain.price_model import PriceEstimate, TransformerConfig
from price_predictor.infrastructure.price_transformer import (
    encode_printing_data,
    load_versioned_model,
)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@dataclass(frozen=True)
class PriceTransformerPredictor:
    """A trained price transformer, loaded, with the tokenizer that reads cards
    for it. Without a tokenizer it loads, and every estimate is refused."""

    model: torch.nn.Module
    config: TransformerConfig
    version: str
    tokenizer: MtgTokenizer | None

    @classmethod
    def load(cls, model_dir: Path, tokenizer: MtgTokenizer | None) -> PriceTransformerPredictor:
        """The model of ``model_dir``'s ``latest.pt``; FileNotFoundError without one."""
        return cls(*load_versioned_model(model_dir), tokenizer)

    def estimate(self, text: str, printing_data: PrintingData | None = None) -> PriceEstimate:
        """The price of the card with this converted text, in euros rounded to
        the cent; ``printing_data`` defaults to ``PrintingData.defaults()``.
        RuntimeError without a tokenizer."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not loaded — run 'vocabulary' first")
        shifted_log = self._shifted_log(
            *self.tokenizer.encode(text, self.config.max_seq_len),
            printing_data or PrintingData.defaults(),
        )
        price = max(math.exp(shifted_log) - self.config.log_offset, 0.0)
        return PriceEstimate(predicted_price_eur=round(price, 2), model_version=self.version)

    def _shifted_log(
        self, input_ids: list[int], attention_mask: list[int], printing_data: PrintingData,
    ) -> float:
        """The network's output for one card."""
        device = _model_device(self.model)
        self.model.eval()
        with torch.no_grad():
            return float(self.model(
                torch.tensor([input_ids], dtype=torch.long).to(device),
                torch.tensor([attention_mask], dtype=torch.long).to(device),
                encode_printing_data(printing_data).unsqueeze(0).to(device),
            ).item())


def predict_batch(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return (predictions, targets) in shifted-log space."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_predictions: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            printing_data_vector = batch["printing_data_vector"].to(device)
            outputs = model(input_ids, attention_mask, printing_data_vector)
            all_predictions.append(outputs.cpu())
            all_targets.append(batch["target"])

    predictions = torch.cat(all_predictions).numpy()
    targets = torch.cat(all_targets).numpy()
    return predictions, targets
