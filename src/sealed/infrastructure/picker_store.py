"""Save and load deck picker checkpoints (.pt files).

Thin mirror of ``ScorerStore``: the same ``(model_state_dict,
optimizer_state_dict, epoch, <best metric>, config, train_config)`` payload,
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
    load_checkpoint,
    required_entry,
    save_checkpoint,
)
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig


@dataclass(frozen=True)
class LoadedPickerCheckpoint:
    """Typed record of everything a picker .pt file stores."""

    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    epoch: int
    best_validation_reward: float
    config: DeckPickerConfig
    train_config: dict[str, Any] | None = None


class PickerStore:
    """Persists deck picker checkpoints using torch.save/load."""

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_validation_reward: float,
        config: DeckPickerConfig,
        path: Path,
        *,
        train_config: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_validation_reward": best_validation_reward,
        }
        if train_config is not None:
            payload["train_config"] = train_config
        save_checkpoint(path, payload, config)

    def load_checkpoint(self, path: Path) -> LoadedPickerCheckpoint:
        payload, config = load_checkpoint(
            path, DeckPickerConfig, weights_only=False,
        )
        return LoadedPickerCheckpoint(
            model_state_dict=payload["model_state_dict"],
            optimizer_state_dict=payload.get("optimizer_state_dict", {}),
            epoch=payload["epoch"],
            best_validation_reward=required_entry(
                payload, "best_validation_reward", path,
                "Train the deck picker again with `train-picker`.",
            ),
            config=config,
            train_config=payload.get("train_config"),
        )

    def load_model(self, path: Path, device: torch.device | str) -> DeckPicker:
        """The picker at ``path``, ready for inference: built from its config,
        its weights loaded, in ``eval()`` mode, on ``device``."""
        checkpoint = self.load_checkpoint(path)
        model = DeckPicker(checkpoint.config)
        model.load_state_dict(checkpoint.model_state_dict)
        return model.eval().to(device)
