"""The ``.pt`` checkpoints of sealed's three models: the sealed encoder, the
deck scorer and the deck picker.

Hides each payload's keys, how a model and its config round-trip through it
(a caller gets the built model, never a state dict), the entries a checkpoint
must hold (and the error naming a missing one), what tells a Phase B scorer
checkpoint from a Phase A one, the optimizer state a resumed run restores and
its move to the device, the ``latest`` and ``best`` files of a training run
with the order they are written in, the encoder-only state a sealed encoder
file keeps, and how a card encoder's family (sealed or price) is told apart.
"""

from sealed.infrastructure.checkpoints._encoder import load_card_encoder, save_sealed_encoder
from sealed.infrastructure.checkpoints._picker import (
    PickerCheckpoint,
    PickerRunFiles,
    PickerSnapshot,
    load_picker,
    load_picker_checkpoint,
)
from sealed.infrastructure.checkpoints._scorer import (
    ScorerCheckpoint,
    ScorerRunFiles,
    ScorerSnapshot,
    load_scorer,
    load_scorer_checkpoint,
)

__all__ = [
    "PickerCheckpoint",
    "PickerRunFiles",
    "PickerSnapshot",
    "ScorerCheckpoint",
    "ScorerRunFiles",
    "ScorerSnapshot",
    "load_card_encoder",
    "load_picker",
    "load_picker_checkpoint",
    "load_scorer",
    "load_scorer_checkpoint",
    "save_sealed_encoder",
]
