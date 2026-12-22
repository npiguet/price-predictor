"""A training checkpoint (.pt file) of the deck scorer or the deck picker,
read back as the model it holds and where its run stood."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import torch.nn as nn
import torch.optim

from price_predictor.infrastructure.torch_checkpoint import (
    MissingCheckpointEntry,
    load_checkpoint,
    required_entry,
)
from sealed.domain.deck_picker import DeckPicker
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.checkpoints._encoder import (
    build_card_encoder,
    require_sealed_encoder_entries,
)
from sealed.infrastructure.checkpoints._kinds import Kind, kind_of
from sealed.infrastructure.checkpoints._optimizer import restore_optimizer

M = TypeVar("M", bound=nn.Module)


def _require_weight(state: dict[str, Any], kind: Kind, path: Path) -> None:
    """Refuse a model state that lacks the weight its kind requires."""
    if kind.required_weight is not None and kind.required_weight not in state:
        raise MissingCheckpointEntry(
            f"Checkpoint {path} has no '{kind.required_weight}' weight in "
            f"'model_state_dict'. {kind.retrain}"
        )


class TrainingCheckpoint(Generic[M]):
    """A scorer's or a picker's checkpoint read from disk: the model it holds,
    where its run stood, and what the run was configured with. Built by
    :func:`load_training_checkpoint` only.

    ``phase`` is ``"B"`` for a checkpoint of a scorer's encoder fine-tuning
    run, which carries its card encoder, and ``"A"`` otherwise.
    """

    def __init__(
        self, payload: dict[str, Any], config: Any, path: Path, model_cls: type[M],
    ) -> None:
        kind = kind_of(model_cls)
        self._config = config
        self._model_cls = model_cls
        self._model_state: dict[str, Any] = payload["model_state_dict"]
        _require_weight(self._model_state, kind, path)
        self._optimizer_state: dict[str, Any] | None = payload.get("optimizer_state_dict")
        self._encoder_state: dict[str, Any] | None = payload.get("encoder_state_dict")
        self._encoder_config: dict[str, Any] | None = payload.get("encoder_config")
        #: The epoch a run resumed from this checkpoint starts at.
        self.next_epoch: int = payload["epoch"] + 1
        #: The best validation metric the run reached: a scorer's accuracy, a
        #: picker's reward.
        self.best: float = required_entry(payload, kind.best_metric, path, kind.retrain)
        #: The run's recorded configuration, a resumed run's flag values.
        self.training_config: dict[str, Any] = required_entry(
            payload, "training_config", path, kind.retrain,
        )

    @property
    def phase(self) -> Literal["A", "B"]:
        return "B" if self._encoder_state is not None else "A"

    @cached_property
    def model(self) -> M:
        """The model, built from its stored config with its weights loaded."""
        model = self._model_cls(self._config)
        model.load_state_dict(self._model_state)
        return model

    @cached_property
    def card_encoder(self) -> nn.Module | None:
        """The card encoder a Phase B checkpoint carries (a sealed or a price
        encoder), built with its weights loaded; None for Phase A."""
        if self._encoder_state is None or self._encoder_config is None:
            return None
        return build_card_encoder(self._encoder_config, self._encoder_state)

    def restore(self, optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        """Put a resumed run's optimizer back where the checkpoint left it,
        its state on ``device``."""
        restore_optimizer(optimizer, self._optimizer_state, device)


def _read(path: Path, kind: Kind) -> tuple[dict[str, Any], Any]:
    """The payload at ``path`` and its stored config; a file whose config is
    another kind's is refused."""
    try:
        return load_checkpoint(path, kind.config_cls, weights_only=False)
    except TypeError as exc:
        raise MissingCheckpointEntry(
            f"Checkpoint {path} is not a {kind.noun} checkpoint: its stored config "
            f"is not a {kind.config_cls.__name__} ({exc})."
        ) from exc


def load_training_checkpoint(path: Path, model_cls: type[M]) -> TrainingCheckpoint[M]:
    """The training checkpoint at ``path`` of the model kind ``model_cls``
    names: ``DeckScorer`` or ``DeckPicker``. ``MissingCheckpointEntry`` names
    an entry it lacks, a part of a sealed card encoder included, or says that
    the file holds another kind of model."""
    payload, config = _read(path, kind_of(model_cls))
    encoder_state = payload.get("encoder_state_dict")
    encoder_config = payload.get("encoder_config")
    if encoder_state is not None and encoder_config is not None:
        require_sealed_encoder_entries(encoder_config, encoder_state, path)
    return TrainingCheckpoint(payload, config, path, model_cls)


def load_scorer(path: Path, device: torch.device | str) -> DeckScorer:
    """The scorer at ``path``, ready for inference: in ``eval()`` mode, on
    ``device``."""
    return load_training_checkpoint(path, DeckScorer).model.eval().to(device)


def load_picker(path: Path, device: torch.device | str) -> DeckPicker:
    """The picker at ``path``, ready for inference: in ``eval()`` mode, on
    ``device``."""
    return load_training_checkpoint(path, DeckPicker).model.eval().to(device)
