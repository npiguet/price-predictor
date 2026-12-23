"""Draft-agent checkpoints as the tests need them on disk."""

from __future__ import annotations

from pathlib import Path

import torch

from draft.domain.agent_model import DraftAgentConfig, DraftAgentModel
from draft.infrastructure.draft_agent_store import DraftAgentSnapshot, DraftAgentStore


def save_agent(tmp_path: Path, *, lr: float, decay_count: int) -> Path:
    """An agent saved by a run at ``lr`` that had decayed it ``decay_count`` times."""
    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    path = tmp_path / "agent.pt"
    DraftAgentStore().save_checkpoint(
        DraftAgentSnapshot(
            model, opt, epoch=2, best_validation_loss=0.5, config=cfg, critic_mean=0.0,
            critic_std=1.0, training_config={"lr": lr}, lr_decay_count=decay_count,
        ),
        path,
    )
    return path
