"""Shared transformer inference helpers used by predict, evaluate, and serve."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from price_predictor.domain.entities import TransformerConfig
from price_predictor.domain.tokenizer import MtgTokenizer
from price_predictor.domain.value_objects import PrintingData
from price_predictor.infrastructure.printing_data_encoder import encode_printing_data


def shifted_log_to_eur(value: float, log_offset: float) -> float:
    """Inverse of the shifted-log target transform: max(exp(value) - log_offset, 0)."""
    return max(float(math.exp(value) - log_offset), 0.0)


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


@dataclass(frozen=True)
class PriceTransformerPredictor:
    """A loaded price transformer, its configuration and the tokenizer that reads
    cards for it."""

    model: torch.nn.Module
    config: TransformerConfig
    tokenizer: MtgTokenizer

    def predict_shifted_log(self, text: str, printing_data: PrintingData | None) -> float:
        """Run a single-card forward pass and return the raw shifted-log prediction."""
        pd = printing_data if printing_data is not None else PrintingData.defaults()
        input_ids, attention_mask = self.tokenizer.encode(text, self.config.max_seq_len)
        printing_data_vector = encode_printing_data(pd)

        device = _model_device(self.model)
        input_ids_t = torch.tensor([input_ids], dtype=torch.long).to(device)
        attention_mask_t = torch.tensor([attention_mask], dtype=torch.long).to(device)
        printing_data_vector_t = printing_data_vector.unsqueeze(0).to(device)

        self.model.eval()
        with torch.no_grad():
            return float(
                self.model(input_ids_t, attention_mask_t, printing_data_vector_t).item()
            )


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
