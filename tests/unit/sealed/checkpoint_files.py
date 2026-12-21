"""Scorer and picker checkpoint files for tests, written the way a training
run writes them, at a path of the test's choosing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sealed.domain.deck_picker import DeckPicker
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.checkpoints import (
    PickerRunFiles,
    PickerSnapshot,
    ScorerRunFiles,
    ScorerSnapshot,
)


def save_scorer_checkpoint(
    path: Path, scorer: DeckScorer, card_encoder: nn.Module | None = None, **run: Any,
) -> None:
    """Write ``scorer`` (and, for a Phase B checkpoint, ``card_encoder``) to
    ``path`` as a run's ``latest``, with a fresh optimizer. ``run`` sets the
    run's ``epoch`` (0), ``best_scorer_accuracy`` (0.5) and ``training_config``
    (empty)."""
    files = ScorerRunFiles(
        path.parent, path.name, f"best-of-{path.name}", run.get("training_config") or {},
    )
    snapshot = ScorerSnapshot(
        scorer, torch.optim.AdamW(scorer.parameters(), lr=1e-3),
        run.get("epoch", 0), run.get("best_scorer_accuracy", 0.5), card_encoder,
    )
    files.save(snapshot, new_best=False)


def save_picker_checkpoint(path: Path, picker: DeckPicker, **run: Any) -> None:
    """Write ``picker`` to ``path`` as a run's ``latest.pt``, with a fresh
    optimizer. ``run`` sets the run's ``epoch`` (0), ``best_validation_reward``
    (0.0) and ``training_config`` (empty)."""
    run_dir = path.parent / f"{path.name}.run"
    snapshot = PickerSnapshot(
        picker, torch.optim.AdamW(picker.parameters(), lr=1e-3),
        run.get("epoch", 0), run.get("best_validation_reward", 0.0),
    )
    PickerRunFiles(run_dir, run.get("training_config") or {}).save(snapshot, new_best=False)
    (run_dir / "latest.pt").replace(path)
    run_dir.rmdir()


def edit_checkpoint(path: Path, edit: Callable[[dict[str, Any]], Any]) -> Path:
    """Rewrite the payload stored at ``path`` with ``edit``; return ``path``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    edit(payload)
    torch.save(payload, path)
    return path
