"""What differs between the checkpoints of sealed's two trained models, the
deck scorer and the deck picker: one row per kind.

Everything else about a training checkpoint (its payload, its reader, a run's
two files) is the same for both and is written once, over a row of this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig


@dataclass(frozen=True)
class Kind:
    """One kind of training checkpoint."""

    #: What the checkpoint is called in a refusal.
    noun: str
    #: The class of the model's stored config.
    config_cls: type
    #: The payload entry holding the best validation metric the run reached.
    best_metric: str
    #: What to do about a checkpoint that lacks an entry.
    retrain: str
    #: A weight the model's state must hold, or None.
    required_weight: str | None = None


#: The kinds, by the class of the model each holds.
_KINDS: dict[type[nn.Module], Kind] = {
    DeckScorer: Kind(
        noun="deck scorer",
        config_cls=ScorerConfig,
        best_metric="best_scorer_accuracy",
        retrain="Train the deck scorer again with `train-scorer`.",
    ),
    # A picker checkpoint carries picker weights only: no scorer or encoder
    # weights (FR-038).
    DeckPicker: Kind(
        noun="deck picker",
        config_cls=DeckPickerConfig,
        best_metric="best_validation_reward",
        retrain="Train the deck picker again with `train-picker`.",
        required_weight="pool_quality_head.weight",
    ),
}


def kind_of(model_cls: type[Any]) -> Kind:
    """The kind of checkpoint that holds a ``model_cls``."""
    return _KINDS[model_cls]
