"""The ``.pt`` checkpoints of sealed's three models: the sealed encoder, the
deck scorer and the deck picker.

Hides each payload's keys, how a model's config round-trips through it, the
entries a checkpoint must hold (and the error naming a missing one), the
encoder-only state a sealed encoder file keeps, the ``latest`` copy beside a
run's own file, and how an encoder checkpoint's family (sealed or price) is told
apart.
"""

from sealed.infrastructure.checkpoints._encoder import SealedEncoderStore, load_card_encoder
from sealed.infrastructure.checkpoints._picker import PickerSnapshot, PickerStore
from sealed.infrastructure.checkpoints._scorer import ScorerSnapshot, ScorerStore

__all__ = [
    "PickerSnapshot",
    "PickerStore",
    "ScorerSnapshot",
    "ScorerStore",
    "SealedEncoderStore",
    "load_card_encoder",
]
