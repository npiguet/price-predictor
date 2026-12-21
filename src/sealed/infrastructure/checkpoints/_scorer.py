"""Save and load scorer model checkpoints (.pt files)."""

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
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.checkpoints._encoder import require_sealed_encoder_entries

_RETRAIN = "Train the deck scorer again with `train-scorer`."


@dataclass(frozen=True)
class LoadedScorerCheckpoint:
    """Typed record of everything a scorer .pt file stores.

    ``encoder_state_dict`` and ``encoder_config`` are populated for Phase B
    checkpoints (encoder fine-tuning) and absent for Phase A checkpoints —
    their presence is the authoritative phase indicator.
    """

    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    epoch: int
    best_scorer_accuracy: float
    config: ScorerConfig
    training_config: dict[str, Any]
    encoder_state_dict: dict[str, Any] | None = None
    encoder_config: dict[str, Any] | None = None


@dataclass(frozen=True)
class ScorerSnapshot:
    """What a scorer checkpoint saves: a training run's scorer and optimizer
    after ``epoch``, the best scorer accuracy so far, the scorer's config and
    the run's ``training_config``.

    ``encoder_state_dict`` and ``encoder_config`` are given for Phase B
    (encoder fine-tuning) only.
    """

    model: nn.Module
    optimizer: torch.optim.Optimizer
    epoch: int
    best_scorer_accuracy: float
    config: ScorerConfig
    training_config: dict[str, Any]
    encoder_state_dict: dict[str, Any] | None = None
    encoder_config: dict[str, Any] | None = None


class ScorerStore:
    """Persists scorer model checkpoints using torch.save/load."""

    def save_checkpoint(self, snapshot: ScorerSnapshot, path: Path) -> None:
        payload: dict[str, Any] = {
            "model_state_dict": snapshot.model.state_dict(),
            "optimizer_state_dict": snapshot.optimizer.state_dict(),
            "epoch": snapshot.epoch,
            "best_scorer_accuracy": snapshot.best_scorer_accuracy,
            "training_config": snapshot.training_config,
        }
        if snapshot.encoder_state_dict is not None:
            payload["encoder_state_dict"] = snapshot.encoder_state_dict
        if snapshot.encoder_config is not None:
            payload["encoder_config"] = snapshot.encoder_config
        save_checkpoint(path, payload, snapshot.config)

    def load_checkpoint(self, path: Path) -> LoadedScorerCheckpoint:
        payload, config = load_checkpoint(
            path, ScorerConfig, weights_only=False,
        )
        encoder_state_dict = payload.get("encoder_state_dict")
        encoder_config = payload.get("encoder_config")
        if encoder_state_dict is not None and encoder_config is not None:
            require_sealed_encoder_entries(encoder_config, encoder_state_dict, path)
        return LoadedScorerCheckpoint(
            model_state_dict=payload["model_state_dict"],
            optimizer_state_dict=payload.get("optimizer_state_dict", {}),
            epoch=payload["epoch"],
            best_scorer_accuracy=required_entry(payload, "best_scorer_accuracy", path, _RETRAIN),
            config=config,
            training_config=required_entry(payload, "training_config", path, _RETRAIN),
            encoder_state_dict=encoder_state_dict,
            encoder_config=encoder_config,
        )

    def load_model(self, path: Path, device: torch.device | str) -> DeckScorer:
        """The scorer at ``path``, ready for inference: built from its config,
        its weights loaded, in ``eval()`` mode, on ``device``."""
        checkpoint = self.load_checkpoint(path)
        model = DeckScorer(checkpoint.config)
        model.load_state_dict(checkpoint.model_state_dict)
        return model.eval().to(device)
