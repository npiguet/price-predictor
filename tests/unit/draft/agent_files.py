"""Draft-agent checkpoints as the tests need them on disk."""

from __future__ import annotations

from dataclasses import make_dataclass
from pathlib import Path
from typing import Any

import torch

from draft.domain.agent_model import CriticScale, DraftAgentConfig, DraftAgentModel
from draft.infrastructure.agent_checkpoints import RunCheckpoints


def small_agent(seed: int = 0, **architecture: Any) -> DraftAgentModel:
    """A one-layer agent for cards of width 8, its weights drawn from ``seed``."""
    torch.manual_seed(seed)
    shape = {"embedding_dim": 8, "packs": 3, "P": 15, "n_layers": 1, "n_heads": 2, **architecture}
    return DraftAgentModel(DraftAgentConfig(**shape))


def run_checkpoints(
    directory: Path, model: DraftAgentModel, critic_scale: CriticScale = CriticScale(0.0, 1.0),
    **recorded: Any,
) -> RunCheckpoints:
    """The checkpoints of a run that trained ``model`` under the flags ``recorded``."""
    flags = {"lr": 1e-3, **recorded, "checkpoint_dir": directory}
    config = make_dataclass("Config", flags)(**flags)
    optimizer = torch.optim.AdamW(model.parameters(), lr=flags["lr"])
    return RunCheckpoints(config, model, optimizer, critic_scale)


def save_agent(directory: Path, model: DraftAgentModel | None = None) -> Path:
    """An imitation-trained agent's checkpoint in ``directory``."""
    return run_checkpoints(directory, model or small_agent()).save_latest(0, 0.5, 0)


def stored(path: Path) -> dict[str, Any]:
    """What the checkpoint at ``path`` holds, as the file has it."""
    return torch.load(path, map_location="cpu", weights_only=True)
