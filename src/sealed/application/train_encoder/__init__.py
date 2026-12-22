"""Training the sealed encoder to predict each card's winnability labels and
its masked words.

Hides the checks before a run, the tokenizing and batching of the cards, the
losses, the epoch loop and its early stop, the validation measures and the
checkpoint that is kept.
"""

from sealed.application.train_encoder._run import (
    PreFlightError,
    TrainEncoderConfig,
    train_encoder,
)

__all__ = ["PreFlightError", "TrainEncoderConfig", "train_encoder"]
