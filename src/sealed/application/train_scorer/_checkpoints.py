"""What ``train-scorer`` saves after an epoch: the run's checkpoint, as its
best too on a new peak scorer accuracy."""

from __future__ import annotations

from dataclasses import dataclass

from sealed.application.train_scorer._training_context import _TrainingContext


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
    ctx.checkpoints.save(accuracy.epoch, best, new_best=new_best)
    return new_best, best
