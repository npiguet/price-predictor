"""The deck picker's checkpoints (.pt files): the two a training run keeps,
and a saved one read back as the picker it holds.

The scorer's payload with another best metric: ``best_validation_reward``, the
best validation reward the run has reached. Picker checkpoints carry picker
weights only — no scorer or encoder weights (FR-038).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import torch.optim

from price_predictor.infrastructure.torch_checkpoint import (
    MissingCheckpointEntry,
    load_checkpoint,
    required_entry,
    save_checkpoint,
)
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.infrastructure.checkpoints._optimizer import restore_optimizer

_RETRAIN = "Train the deck picker again with `train-picker`."
_POOL_QUALITY_KEY = "pool_quality_head.weight"
_LATEST_FILENAME = "latest.pt"


@dataclass(frozen=True)
class PickerSnapshot:
    """A picker training run after ``epoch``: its picker and optimizer, and
    the best validation reward so far."""

    picker: DeckPicker
    optimizer: torch.optim.Optimizer
    epoch: int
    best_validation_reward: float


class PickerRunFiles:
    """The two checkpoints a picker run keeps in ``directory``: ``latest.pt``,
    written at every validation, and the run's own ``best_{timestamp}.pt``,
    written on a new best validation reward. Each carries ``training_config``, the
    run's recorded configuration, which a resumed run reads its flags from."""

    def __init__(self, directory: Path, training_config: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._latest = directory / _LATEST_FILENAME
        #: Where this run's best picker is written.
        self.best_path = directory / f"best_{timestamp}.pt"
        self._training_config = training_config

    def save(self, snapshot: PickerSnapshot, *, new_best: bool) -> None:
        """Write ``snapshot`` as ``latest.pt`` and, on a new best, as the
        run's best too: one payload for both."""
        payload: dict[str, Any] = {
            "model_state_dict": snapshot.picker.state_dict(),
            "optimizer_state_dict": snapshot.optimizer.state_dict(),
            "epoch": snapshot.epoch,
            "best_validation_reward": snapshot.best_validation_reward,
            "training_config": self._training_config,
        }
        save_checkpoint(self._latest, payload, snapshot.picker.config)
        if new_best:
            save_checkpoint(self.best_path, payload, snapshot.picker.config)


class PickerCheckpoint:
    """A picker checkpoint read from disk: the picker it holds, where its run
    stood, and what the run was configured with."""

    def __init__(self, payload: dict[str, Any], config: DeckPickerConfig, path: Path) -> None:
        self._config = config
        self._picker_state: dict[str, Any] = payload["model_state_dict"]
        if _POOL_QUALITY_KEY not in self._picker_state:
            raise MissingCheckpointEntry(
                f"Checkpoint {path} has no '{_POOL_QUALITY_KEY}' weight in "
                f"'model_state_dict'. {_RETRAIN}"
            )
        self._optimizer_state: dict[str, Any] | None = payload.get("optimizer_state_dict")
        #: The epoch a run resumed from this checkpoint starts at.
        self.next_epoch: int = payload["epoch"] + 1
        self.best_validation_reward: float = required_entry(
            payload, "best_validation_reward", path, _RETRAIN,
        )
        #: The run's recorded configuration, a resumed run's flag values.
        self.training_config: dict[str, Any] = required_entry(
            payload, "training_config", path, _RETRAIN,
        )

    @cached_property
    def picker(self) -> DeckPicker:
        """The picker, built from its stored config with its weights loaded."""
        picker = DeckPicker(self._config)
        picker.load_state_dict(self._picker_state)
        return picker

    def restore(self, optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        """Put a resumed run's optimizer back where the checkpoint left it,
        its state on ``device``."""
        restore_optimizer(optimizer, self._optimizer_state, device)


def load_picker_checkpoint(path: Path) -> PickerCheckpoint:
    """The picker checkpoint at ``path``. ``MissingCheckpointEntry`` names an
    entry it lacks."""
    payload, config = load_checkpoint(path, DeckPickerConfig, weights_only=False)
    return PickerCheckpoint(payload, config, path)


def load_picker(path: Path, device: torch.device | str) -> DeckPicker:
    """The picker at ``path``, ready for inference: in ``eval()`` mode, on
    ``device``."""
    return load_picker_checkpoint(path).picker.eval().to(device)
