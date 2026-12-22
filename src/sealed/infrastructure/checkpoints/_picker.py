"""The two checkpoints (.pt files) a deck picker's training run keeps.

The scorer's payload with another best metric: ``best_validation_reward``, the
best validation reward the run has reached. Picker checkpoints carry picker
weights only — no scorer or encoder weights (FR-038).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch.optim

from price_predictor.infrastructure.torch_checkpoint import save_checkpoint
from sealed.domain.deck_picker import DeckPicker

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
