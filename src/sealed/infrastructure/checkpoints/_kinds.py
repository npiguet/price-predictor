"""What differs between the checkpoints of sealed's two trained models, the
deck scorer and the deck picker: one row per kind.

Everything else about a training checkpoint (its payload, its reader, the
order a run's two files are written in) is the same for both and is written
once, over a row of this table.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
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
    #: The names of a run's ``latest`` and ``best`` files, given the run's
    #: config, the model it trains and the card encoder it trains beside it
    #: (or None).
    file_names: Callable[[Any, Any, nn.Module | None], tuple[str, str]]
    #: A weight the model's state must hold, or None.
    required_weight: str | None = None


#: What a scorer's file names end with for each margin weighting but ``none``,
#: so that a weighted run does not overwrite an unweighted one of the same
#: architecture.
_MARGIN_SUFFIXES = {"linear": "_mwlin", "log": "_mwlog"}


def _scorer_file_names(
    config: Any, scorer: DeckScorer, card_encoder: nn.Module | None,
) -> tuple[str, str]:
    """A scorer run's files: ``best`` named for the scorer's architecture and
    the run's learning rates, both for the margin weighting, and both marked
    ``phaseB`` on an encoder fine-tuning run, whose files must not overwrite
    those of the Phase A run it started from in the same directory.

    The architecture is read off the scorer the run trains, never off the
    trainer's config: a run started from a checkpoint trains the scorer it
    loaded, whatever the trainer's architecture flags default to."""
    suffix = _MARGIN_SUFFIXES.get(config.margin_weighting, "")
    built = scorer.config
    trained = (
        f"l{built.n_layers}_h{built.n_heads}_s{built.n_seeds}"
        f"_ff{built.d_ff}_mlp{built.mlp_hidden}_lr{config.lr}"
    )
    if card_encoder is None:
        return f"latest{suffix}.pt", f"best_{trained}{suffix}.pt"
    return (
        f"latest_phaseB{suffix}.pt",
        f"best_phaseB_{trained}_cenclr{config.card_encoder_lr}{suffix}.pt",
    )


def _picker_file_names(
    _config: Any, _picker: DeckPicker, _card_encoder: nn.Module | None,
) -> tuple[str, str]:
    """A picker run's files: its best is its own, named for the time the run
    started."""
    return "latest.pt", f"best_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"


#: The kinds, by the class of the model each holds.
_KINDS: dict[type[nn.Module], Kind] = {
    DeckScorer: Kind(
        noun="deck scorer",
        config_cls=ScorerConfig,
        best_metric="best_scorer_accuracy",
        retrain="Train the deck scorer again with `train-scorer`.",
        file_names=_scorer_file_names,
    ),
    # A picker checkpoint carries picker weights only: no scorer or encoder
    # weights (FR-038).
    DeckPicker: Kind(
        noun="deck picker",
        config_cls=DeckPickerConfig,
        best_metric="best_validation_reward",
        retrain="Train the deck picker again with `train-picker`.",
        file_names=_picker_file_names,
        required_weight="pool_quality_head.weight",
    ),
}


def kind_of(model_cls: type[Any]) -> Kind:
    """The kind of checkpoint that holds a ``model_cls``."""
    return _KINDS[model_cls]
