"""What a ``train-scorer`` checkpoint holds: the rolling ``latest`` saved
every epoch, the ``best`` saved on a new peak scorer accuracy, the
Phase B encoder beside the scorer, and the flattened run config."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sealed.application.scorer_training_context import _TrainingContext
from sealed.infrastructure.checkpoints import ScorerSnapshot

if TYPE_CHECKING:
    from sealed.application.train_scorer import TrainScorerConfig


@dataclass(frozen=True)
class EpochAccuracy:
    """One epoch's scorer accuracy beside the best one before it: what
    decides whether the epoch's checkpoint is also the new best."""

    epoch: int
    scorer_accuracy: float
    best_so_far: float


def _persist_checkpoint(ctx: _TrainingContext, accuracy: EpochAccuracy) -> tuple[bool, float]:
    """Save the epoch's checkpoint, as the run's best too on a new peak; it
    records the best scorer accuracy including this epoch, so a run resumed
    from it starts from the right best."""
    new_best = accuracy.scorer_accuracy > accuracy.best_so_far
    best = accuracy.scorer_accuracy if new_best else accuracy.best_so_far
    ctx.files.save(
        ScorerSnapshot(ctx.model, ctx.optimizer, accuracy.epoch, best, ctx.encoder),
        new_best=new_best,
    )
    return new_best, best


def _build_training_config(config: TrainScorerConfig) -> dict[str, Any]:
    """Flatten ``TrainScorerConfig`` to a JSON-friendly dict for checkpoint persistence.

    ``Path``-typed values become strings; ``None`` is preserved (FR-009,
    Decision §1, contracts/checkpoint-format.md §training_config Schema).
    """
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}
