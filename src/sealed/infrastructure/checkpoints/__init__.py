"""The ``.pt`` checkpoints of sealed's three models: the sealed encoder, the
deck scorer and the deck picker.

Hides each payload's keys, how a model and its config round-trip through it
(a caller gets the built model, never a state dict), the entries a checkpoint
must hold (and the error naming a missing one), what tells a scorer's
checkpoint from a picker's and a Phase B scorer checkpoint from a Phase A one,
the optimizer state a resumed run restores and its move to the device, the
``latest`` and ``best`` files of a training run with the order they are written
in, the encoder-only state a sealed encoder file keeps, and how a card
encoder's family (sealed or price) is told apart.
"""

from sealed.infrastructure.checkpoints._encoder import load_card_encoder, save_sealed_encoder
from sealed.infrastructure.checkpoints._picker import PickerRunFiles, PickerSnapshot
from sealed.infrastructure.checkpoints._scorer import ScorerRunFiles, ScorerSnapshot
from sealed.infrastructure.checkpoints._training import (
    TrainingCheckpoint,
    load_picker,
    load_scorer,
    load_training_checkpoint,
)

__all__ = [
    "PickerRunFiles",
    "PickerSnapshot",
    "ScorerRunFiles",
    "ScorerSnapshot",
    "TrainingCheckpoint",
    "load_card_encoder",
    "load_picker",
    "load_scorer",
    "load_training_checkpoint",
    "save_sealed_encoder",
]
