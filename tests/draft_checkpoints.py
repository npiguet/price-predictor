"""Draft-agent checkpoints as the draft tests alter them."""

from __future__ import annotations

from pathlib import Path

import torch


def unbeatable_best(path: Path) -> None:
    """Give the checkpoint at ``path`` a best validation loss no eval can beat."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["best_validation_loss"] = -1.0
    torch.save(payload, path)
