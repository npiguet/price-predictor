"""The sklearn price model: trained, scored on its validation set, and asked for a card's price."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from cards.domain.converted_card import Card
from price_predictor.application.feature_engineering import FeatureEngineering
from price_predictor.application.price_metrics import compute_regression_metrics
from price_predictor.application.priced_cards import CardDataPaths, load_parsed_cards
from price_predictor.domain.price_model import EvaluationMetrics, PriceEstimate, TrainedModel
from price_predictor.infrastructure.sklearn_model_files import load_model, save_model

logger = logging.getLogger(__name__)

__all__ = [
    "EvaluateResult",
    "SklearnPriceModel",
    "TrainResult",
    "evaluate_sklearn_model",
    "train_sklearn_model",
]


@dataclass
class TrainResult:
    """Result of a training run."""

    trained_model: TrainedModel
    model_path: Path
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    cards_skipped: int = 0


def train_sklearn_model(
    cards: CardDataPaths,
    output_path: Path,
    *,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
) -> TrainResult:
    """Train on the cards with a price and save the model, as its version and as
    ``latest``, in ``output_path``."""
    dataset = load_parsed_cards(cards)
    logger.info(
        "Parsed %d cards (%d parse errors)",
        len(dataset.cards) + dataset.skipped_reasons.get("no_printings_match", 0),
        dataset.skipped_reasons.get("parse_error", 0),
    )
    if len(dataset.cards) < 2:
        raise ValueError(
            f"Insufficient training data: only {len(dataset.cards)} cards with prices. "
            "Need at least 2 cards to train."
        )
    logger.info("Training on %d cards, skipped %d", len(dataset.cards), dataset.total_skipped)

    fe = FeatureEngineering(random_seed=random_seed)
    fe.fit(dataset.cards)
    X = fe.transform(dataset.cards)
    y = np.log(np.array(dataset.prices))
    logger.info("Feature engineering complete (%d features)", X.shape[1])

    # Too few samples make no meaningful split: train on all of them.
    if len(dataset.cards) >= 5:
        X, _X_validation, y, _y_validation = train_test_split(
            X, y, test_size=validation_fraction, random_state=random_seed
        )

    logger.info("Training model...")
    model = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=random_seed)
    model.fit(X, y)
    logger.info("Model training complete")

    version, model_path = save_model({"model": model, "feature_engineering": fe}, output_path)
    logger.info("Model saved: %s", version)

    return TrainResult(
        trained_model=TrainedModel(
            model_version=version,
            training_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            card_count=len(dataset.cards),
            price_range_min_eur=min(dataset.prices),
            price_range_max_eur=max(dataset.prices),
        ),
        model_path=model_path,
        skipped_reasons=dataset.skipped_reasons,
        cards_skipped=dataset.total_skipped,
    )


@dataclass(frozen=True)
class SklearnPriceModel:
    """A trained sklearn price model, loaded: the regressor, the features it
    reads and its model version."""

    regressor: GradientBoostingRegressor
    feature_engineering: FeatureEngineering
    version: str

    @classmethod
    def load(cls, model_path: Path) -> SklearnPriceModel:
        """The model saved at ``model_path``; ModelNotFoundError without one."""
        artifact = load_model(model_path)
        return cls(
            artifact["model"], artifact["feature_engineering"], artifact["model_version"],
        )

    def estimate(self, card: Card) -> PriceEstimate:
        """The card's price, in euros rounded to the cent."""
        price = float(self.prices([card])[0])
        return PriceEstimate(
            predicted_price_eur=round(price, 2), model_version=self.version,
        )

    def prices(self, cards: list[Card]) -> np.ndarray:
        """The cards' prices in euros, unrounded."""
        return np.exp(self.regressor.predict(self.feature_engineering.transform(cards)))


@dataclass
class EvaluateResult:
    """Result of an evaluation run."""

    metrics: EvaluationMetrics
    model_version: str
    per_card: list[dict] | None = None


def evaluate_sklearn_model(
    model_path: Path,
    cards: CardDataPaths,
    *,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
) -> EvaluateResult:
    """Score a saved model on the validation set, drawn again with the seed it
    was trained with. ModelNotFoundError without a model."""
    logger.info("Loading model from %s...", model_path)
    model = SklearnPriceModel.load(model_path)

    dataset = load_parsed_cards(cards)
    if len(dataset.cards) < 2:
        raise ValueError("Insufficient data for evaluation")

    _, validation_indices = train_test_split(
        list(range(len(dataset.cards))), test_size=validation_fraction, random_state=random_seed
    )
    validation_cards = [dataset.cards[i] for i in validation_indices]
    validation_prices = np.array([dataset.prices[i] for i in validation_indices])

    logger.info(
        "Computing predictions on the validation set (%d cards)...", len(validation_cards),
    )
    predicted_prices = model.prices(validation_cards)
    metrics = compute_regression_metrics(validation_prices, predicted_prices)
    abs_errors = np.abs(predicted_prices - validation_prices)
    per_card = [
        {
            "name": card.name,
            "actual_price_eur": round(float(validation_prices[i]), 2),
            "predicted_price_eur": round(float(predicted_prices[i]), 2),
            "absolute_error_eur": round(float(abs_errors[i]), 2),
        }
        for i, card in enumerate(validation_cards)
    ]
    logger.info("Evaluation complete")

    return EvaluateResult(metrics=metrics, model_version=model.version, per_card=per_card)
