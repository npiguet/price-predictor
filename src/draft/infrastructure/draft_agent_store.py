"""Save and load draft-agent checkpoints (.pt files).

Mirrors ``sealed/infrastructure/picker_store.py``: ``model_state_dict`` +
``config`` + ``epoch`` + ``best_validation_loss`` + optimizer state + training
metadata. The draft agent additionally stores the critic-target
standardization ``mean``/``std`` so inference can de-standardize the critic
back to raw scorer-score space (FR-032, FR-040, FR-041), plus the LR-plateau
``lr_decay_count`` so a resumed run continues annealing where it left off. No
encoder/scorer weights — agent weights only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn
import torch.optim

from draft.domain.draft_agent_model import DraftAgentConfig, DraftAgentModel
from price_predictor.infrastructure.torch_checkpoint import (
    load_checkpoint,
    required_entry,
    save_checkpoint,
)

_RETRAIN = (
    "Train the draft agent again with `train-draft-agent`, `train-draft-agent-rl` "
    "or `train-draft-agent-online`."
)


@dataclass(frozen=True)
class LoadedDraftAgentCheckpoint:
    """Typed record of everything a draft-agent .pt file stores."""

    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    epoch: int
    best_validation_loss: float
    config: DraftAgentConfig
    critic_mean: float
    critic_std: float
    training_config: dict[str, Any]
    lr_decay_count: int = 0
    # RL-produced checkpoints (spec 020 FR-019) carry this; gen-1 / imitation
    # checkpoints leave it None. Self-describes the generation lineage and the RL
    # hyper-parameters so the next self-play cycle can read them back.
    rl_metadata: dict[str, Any] | None = None


class DraftAgentStore:
    """Persists draft-agent checkpoints using torch.save/load."""

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_validation_loss: float,
        config: DraftAgentConfig,
        path: Path,
        *,
        critic_mean: float,
        critic_std: float,
        training_config: dict[str, Any],
        lr_decay_count: int = 0,
        rl_metadata: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_validation_loss": best_validation_loss,
            "critic_mean": critic_mean,
            "critic_std": critic_std,
            "lr_decay_count": lr_decay_count,
            "training_config": training_config,
        }
        if rl_metadata is not None:
            payload["rl_metadata"] = rl_metadata
        save_checkpoint(path, payload, config)

    def load_checkpoint(self, path: Path) -> LoadedDraftAgentCheckpoint:
        payload, config = load_checkpoint(
            path, DraftAgentConfig, weights_only=False,
        )
        return LoadedDraftAgentCheckpoint(
            model_state_dict=payload["model_state_dict"],
            optimizer_state_dict=payload.get("optimizer_state_dict", {}),
            epoch=payload["epoch"],
            best_validation_loss=required_entry(
                payload, "best_validation_loss", path, _RETRAIN,
            ),
            config=config,
            critic_mean=required_entry(payload, "critic_mean", path, _RETRAIN),
            critic_std=required_entry(payload, "critic_std", path, _RETRAIN),
            training_config=required_entry(payload, "training_config", path, _RETRAIN),
            lr_decay_count=required_entry(payload, "lr_decay_count", path, _RETRAIN),
            rl_metadata=payload.get("rl_metadata"),
        )

    def load_model(self, path: Path, device: torch.device | str) -> DraftAgentModel:
        """The draft agent at ``path``, ready for inference: built from its
        config, its weights loaded, in ``eval()`` mode, on ``device``."""
        checkpoint = self.load_checkpoint(path)
        model = DraftAgentModel(checkpoint.config)
        model.load_state_dict(checkpoint.model_state_dict)
        return model.eval().to(device)
