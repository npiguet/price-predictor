"""The price transformer: trained, scored on its validation set, and asked for a card's price.

Hides how a card's text and printing data become the model's input, the shifted
log its prices are learned in, and how a training run picks the epoch it keeps.
"""

from price_predictor.application.price_transformer._evaluation import evaluate_transformer
from price_predictor.application.price_transformer._inference import (
    PredictTransformerUseCase,
    PriceTransformerPredictor,
    shifted_log_to_eur,
)
from price_predictor.application.price_transformer._training import (
    TransformerArchitecture,
    TransformerTrainingInputs,
    TransformerTrainingSettings,
    train_transformer,
)

__all__ = [
    "PredictTransformerUseCase",
    "PriceTransformerPredictor",
    "TransformerArchitecture",
    "TransformerTrainingInputs",
    "TransformerTrainingSettings",
    "evaluate_transformer",
    "shifted_log_to_eur",
    "train_transformer",
]
