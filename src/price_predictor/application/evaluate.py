"""Evaluate model use case: compute accuracy metrics on validation data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from price_predictor.application.converted_card_dataset import CardDataPaths, load_parsed_cards
from price_predictor.application.feature_engineering import FeatureEngineering
from price_predictor.application.metrics import compute_regression_metrics
from price_predictor.domain.price_model import EvaluationMetrics
from price_predictor.infrastructure.model_store import load_model
from price_predictor.infrastructure.mtgjson_loader import build_printing_data_map

logger = logging.getLogger(__name__)


@dataclass
class EvaluateResult:
    """Result of an evaluation run."""

    metrics: EvaluationMetrics
    model_version: str
    per_card: list[dict] | None = None


class EvaluateModelUseCase:
    """Load a trained model, re-derive the validation set, and compute accuracy metrics."""

    def execute(
        self,
        model_path: Path,
        cards: CardDataPaths,
        validation_fraction: float = 0.2,
        random_seed: int = 42,
    ) -> EvaluateResult:
        # Load model
        logger.info("Loading model from %s...", model_path)
        artifact = load_model(model_path)
        model = artifact["model"]
        fe: FeatureEngineering = artifact["feature_engineering"]

        printing_data_map, price_map = build_printing_data_map(
            cards.printings_path, cards.prices_path,
        )
        dataset = load_parsed_cards(cards.output_dir, price_map, printing_data_map)
        eval_cards = dataset.cards
        eval_prices = dataset.prices

        if len(eval_cards) < 2:
            raise ValueError("Insufficient data for evaluation")

        # Re-derive the validation set using the same seed
        all_indices = list(range(len(eval_cards)))
        _, validation_indices = train_test_split(
            all_indices, test_size=validation_fraction, random_state=random_seed
        )

        validation_cards = [eval_cards[i] for i in validation_indices]
        validation_prices = np.array([eval_prices[i] for i in validation_indices])

        if len(validation_cards) == 0:
            raise ValueError("Validation set is empty")

        # Predict
        logger.info(
            "Computing predictions on the validation set (%d cards)...", len(validation_cards),
        )
        X_validation = fe.transform(validation_cards)
        log_predicted = model.predict(X_validation)
        predicted_prices = np.exp(log_predicted)

        metrics = compute_regression_metrics(validation_prices, predicted_prices)

        abs_errors = np.abs(predicted_prices - validation_prices)
        per_card = []
        for i, card in enumerate(validation_cards):
            per_card.append({
                "name": card.name,
                "actual_price_eur": round(float(validation_prices[i]), 2),
                "predicted_price_eur": round(float(predicted_prices[i]), 2),
                "absolute_error_eur": round(float(abs_errors[i]), 2),
            })

        logger.info("Evaluation complete")

        model_version = model_path.stem

        return EvaluateResult(
            metrics=metrics,
            model_version=model_version,
            per_card=per_card,
        )
