"""Save and load deck picker checkpoints (.pt files).

Thin mirror of ``ScorerStore``: the same ``(model_state_dict,
optimizer_state_dict, epoch, <best metric>, config, training_config)`` payload,
whose best metric is ``best_validation_reward``, the best validation reward the
run has reached. Picker checkpoints carry picker weights only — no scorer or
encoder weights (FR-038).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn
import torch.optim

from price_predictor.infrastructure.torch_checkpoint import (
    MissingCheckpointEntry,
    load_checkpoint,
    required_entry,
    save_checkpoint,
)
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig

_RETRAIN = "Train the deck picker again with `train-picker`."
_POOL_QUALITY_KEY = "pool_quality_head.weight"


@dataclass(frozen=True)
class LoadedPickerCheckpoint:
    """Typed record of everything a picker .pt file stores."""

    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    epoch: int
    best_validation_reward: float
    config: DeckPickerConfig
    training_config: dict[str, Any]


@dataclass(frozen=True)
class PickerSnapshot:
    """What a picker checkpoint saves: a training run's picker and optimizer
    after ``epoch``, the best validation reward so far, the picker's config and
    the run's ``training_config``."""

    model: nn.Module
    optimizer: torch.optim.Optimizer
    epoch: int
    best_validation_reward: float
    config: DeckPickerConfig
    training_config: dict[str, Any]


class PickerStore:
    """Persists deck picker checkpoints using torch.save/load."""

    def save_checkpoint(self, snapshot: PickerSnapshot, path: Path) -> None:
        payload: dict[str, Any] = {
            "model_state_dict": snapshot.model.state_dict(),
            "optimizer_state_dict": snapshot.optimizer.state_dict(),
            "epoch": snapshot.epoch,
            "best_validation_reward": snapshot.best_validation_reward,
            "training_config": snapshot.training_config,
        }
        save_checkpoint(path, payload, snapshot.config)

    def load_checkpoint(self, path: Path) -> LoadedPickerCheckpoint:
        payload, config = load_checkpoint(
            path, DeckPickerConfig, weights_only=False,
        )
        model_state_dict = payload["model_state_dict"]
        if _POOL_QUALITY_KEY not in model_state_dict:
            raise MissingCheckpointEntry(
                f"Checkpoint {path} has no '{_POOL_QUALITY_KEY}' weight in "
                f"'model_state_dict'. {_RETRAIN}"
            )
        return LoadedPickerCheckpoint(
            model_state_dict=model_state_dict,
            optimizer_state_dict=payload.get("optimizer_state_dict", {}),
            epoch=payload["epoch"],
            best_validation_reward=required_entry(
                payload, "best_validation_reward", path, _RETRAIN,
            ),
            config=config,
            training_config=required_entry(payload, "training_config", path, _RETRAIN),
        )

    def load_model(self, path: Path, device: torch.device | str) -> DeckPicker:
        """The picker at ``path``, ready for inference: built from its config,
        its weights loaded, in ``eval()`` mode, on ``device``."""
        checkpoint = self.load_checkpoint(path)
        model = DeckPicker(checkpoint.config)
        model.load_state_dict(checkpoint.model_state_dict)
        return model.eval().to(device)
