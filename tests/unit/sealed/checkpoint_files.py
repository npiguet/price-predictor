"""Scorer and picker checkpoint files for tests, written the way a training
run writes them, at a path of the test's choosing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from sealed.application.train_picker import TrainPickerConfig
from sealed.application.train_scorer import TrainScorerConfig
from sealed.domain.card_embedding_layout import total_dim
from sealed.domain.deck_picker import DeckPicker
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.checkpoints import RunCheckpoints

#: A scorer for a test the scorer's size is nothing to: the default one has 16
#: million weights. No field holds its default, so a config that reads back
#: equal to this one was read, not filled in.
TINY_SCORER = ScorerConfig(
    d_model=total_dim(16), n_layers=1, n_heads=2, n_seeds=2, d_ff=32, mlp_hidden=16, dropout=0.0,
)


def tiny_scorer() -> DeckScorer:
    return DeckScorer(TINY_SCORER)


def scorer_payload_without_accuracy() -> dict[str, Any]:
    """A hand-written scorer payload lacking ``best_scorer_accuracy`` and
    ``training_config``, and nothing else a reader requires."""
    return {
        "model_state_dict": tiny_scorer().state_dict(),
        "optimizer_state_dict": {},
        "epoch": 7,
        "config": asdict(TINY_SCORER),
    }


def scorer_run_config(run_dir: Path, **flags: Any) -> TrainScorerConfig:
    """A scorer trainer's config writing to ``run_dir``; ``flags`` set its other fields."""
    return TrainScorerConfig(Path("outcomes.txt"), Path("cards"), run_dir, **flags)


def picker_run_config(run_dir: Path, **flags: Any) -> TrainPickerConfig:
    """A picker trainer's config writing to ``run_dir``; ``flags`` set its other fields."""
    return TrainPickerConfig(
        Path("pools.txt"), Path("scorer.pt"), Path("cards"), run_dir, **flags,
    )


def best_checkpoint(run_dir: Path) -> Path:
    """The best checkpoint of the one run that wrote to ``run_dir``."""
    (best,) = run_dir.glob("best_*.pt")
    return best


def _keep_latest(run_dir: Path, path: Path, training_config: dict[str, Any]) -> None:
    """Move the ``latest`` of the run in ``run_dir`` to ``path``, recording
    ``training_config`` in it, and remove the run directory."""
    (latest,) = run_dir.glob("latest*.pt")
    latest.replace(path)
    run_dir.rmdir()
    edit_checkpoint(path, lambda payload: payload.update(training_config=training_config))


def save_scorer_checkpoint(
    path: Path, scorer: DeckScorer, card_encoder: nn.Module | None = None, **run: Any,
) -> None:
    """Write ``scorer`` (and, for a Phase B checkpoint, ``card_encoder``) to
    ``path`` as a run's ``latest``, with a fresh optimizer. ``run`` sets the
    run's ``epoch`` (0), ``best_scorer_accuracy`` (0.5) and ``training_config``
    (empty)."""
    run_dir = path.parent / f"{path.name}.run"
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=1e-3)
    RunCheckpoints(scorer_run_config(run_dir), scorer, optimizer, card_encoder).save(
        run.get("epoch", 0), run.get("best_scorer_accuracy", 0.5), new_best=False,
    )
    _keep_latest(run_dir, path, run.get("training_config") or {})


def save_picker_checkpoint(path: Path, picker: DeckPicker, **run: Any) -> None:
    """Write ``picker`` to ``path`` as a run's ``latest.pt``, with a fresh
    optimizer. ``run`` sets the run's ``epoch`` (0), ``best_validation_reward``
    (0.0) and ``training_config`` (empty)."""
    run_dir = path.parent / f"{path.name}.run"
    optimizer = torch.optim.AdamW(picker.parameters(), lr=1e-3)
    RunCheckpoints(picker_run_config(run_dir), picker, optimizer).save(
        run.get("epoch", 0), run.get("best_validation_reward", 0.0), new_best=False,
    )
    _keep_latest(run_dir, path, run.get("training_config") or {})


def edit_checkpoint(path: Path, edit: Callable[[dict[str, Any]], Any]) -> Path:
    """Rewrite the payload stored at ``path`` with ``edit``; return ``path``."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    edit(payload)
    torch.save(payload, path)
    return path
