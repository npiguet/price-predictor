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
from price_predictor.infrastructure.mtgjson_loader import build_printing_data_map
from price_predictor.infrastructure.sklearn_model_files import load_model, save_model

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Result of a training run."""

    trained_model: TrainedModel
    model_path: Path
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    cards_skipped: int = 0


class TrainModelUseCase:
    """Orchestrate training: parse cards, join prices, train model, save artifact."""

    def execute(
        self,
        cards: CardDataPaths,
        output_path: Path,
        validation_fraction: float = 0.2,
        random_seed: int = 42,
    ) -> TrainResult:
        printing_data_map, price_map = build_printing_data_map(
            cards.printings_path, cards.prices_path,
        )
        dataset = load_parsed_cards(cards.output_dir, price_map, printing_data_map)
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

        training_cards = dataset.cards
        training_prices = dataset.prices
        skipped_reasons = dataset.skipped_reasons
        total_skipped = dataset.total_skipped

        logger.info(
            "Training on %d cards, skipped %d", len(training_cards), total_skipped
        )

        # 5. Log-transform prices
        log_prices = np.log(np.array(training_prices))

        # 6. Fit feature engineering
        fe = FeatureEngineering(random_seed=random_seed)
        fe.fit(training_cards)

        # 7. Transform to feature matrix
        X = fe.transform(training_cards)
        y = log_prices

        logger.info("Feature engineering complete (%d features)", X.shape[1])

        # 8. Train/validation set
        if len(training_cards) >= 5:
            X_train, _X_validation, y_train, _y_validation = train_test_split(
                X, y, test_size=validation_fraction, random_state=random_seed
            )
        else:
            # Too few samples for a meaningful split
            X_train, y_train = X, y

        # 9. Train model
        logger.info("Training model...")
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=random_seed,
        )
        model.fit(X_train, y_train)
        logger.info("Model training complete")

        # 10. Save model + feature engineering
        output_path.mkdir(parents=True, exist_ok=True)
        version, model_path = save_model(
            {"model": model, "feature_engineering": fe},
            output_path,
        )
        logger.info("Model saved: %s", version)

        # 11. Build metadata
        trained_model = TrainedModel(
            model_version=version,
            training_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            card_count=len(training_cards),
            price_range_min_eur=min(training_prices),
            price_range_max_eur=max(training_prices),
        )

        return TrainResult(
            trained_model=trained_model,
            model_path=model_path,
            skipped_reasons=skipped_reasons,
            cards_skipped=total_skipped,
        )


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


class PredictPriceUseCase:
    """Load a trained model and predict the EUR price for a card."""

    def execute(self, card: Card, model_path: Path) -> PriceEstimate:
        """Predict the price for a single card.

        Args:
            card: Card entity with attributes to predict from.
            model_path: Path to the trained model .joblib file.

        Returns:
            PriceEstimate with predicted EUR price and model version.
        """
        artifact = load_model(model_path)
        model = artifact["model"]
        fe: FeatureEngineering = artifact["feature_engineering"]

        # Transform card to feature vector
        X = fe.transform([card])

        # Predict log-price and exp-transform back to EUR
        log_price = model.predict(X)[0]
        predicted_price = float(np.exp(log_price))

        return PriceEstimate(
            predicted_price_eur=round(predicted_price, 2),
            model_version=model_path.stem,
        )
