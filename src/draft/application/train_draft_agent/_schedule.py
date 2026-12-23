"""When a draft-agent training run decays its learning rate, and the count of evals
without a new best that decides it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from draft.infrastructure.agent_checkpoints import AgentCheckpoint

__all__ = ["LearningRate", "TrainingProgress", "inherited_decays", "lr_floor"]


class _LrConfig(Protocol):
    """The learning-rate flags every trainer's config has."""

    lr: float
    lr_decay_patience: int | None
    lr_decay_factor: float
    min_lr: float | None


def lr_floor(config: _LrConfig) -> float:
    """The rate no plateau decay goes below: ``--min-lr``, by default ``lr * 1e-3``."""
    return config.min_lr if config.min_lr is not None else config.lr * 1e-3


class LearningRate:
    """An optimizer's learning rate over a run: a linear warmup, then ``config.lr``,
    times ``lr_decay_factor`` for every plateau decay taken.

    ``decays_taken`` is what a resumed run continues from. A decay scales the rate
    without running the warmup again.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, config: _LrConfig, *, warmup_steps: float,
        decays_taken: int = 0,
    ) -> None:
        """Put ``optimizer`` on ``config.lr``. ``warmup_steps`` may be a fraction of an
        epoch's steps: it is rounded up, to at least one."""
        self._config = config
        self.decays_taken = decays_taken
        self._warmup_steps = max(1, math.ceil(warmup_steps))
        # A restored optimizer carries the rate it was saved with, and the ``initial_lr``
        # its own LambdaLR stored. A new LambdaLR takes its base from ``initial_lr`` when
        # there is one, so leaving it would silently defeat a ``--lr`` override.
        for group in optimizer.param_groups:
            group["lr"] = config.lr
            group.pop("initial_lr", None)
        self._scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self._multiplier)

    def _multiplier(self, step: int) -> float:
        warm = float(step) / float(self._warmup_steps) if step < self._warmup_steps else 1.0
        return warm * self._decay()

    def _decay(self) -> float:
        return self._config.lr_decay_factor ** self.decays_taken

    @property
    def current(self) -> float:
        """The rate the decays taken leave, whatever the warmup."""
        return self._config.lr * self._decay()

    def step(self) -> None:
        """Advance the warmup; call after each optimizer step."""
        self._scheduler.step()

    def after_eval(self, evals_since_best: int) -> float | None:
        """Decay once ``--lr-decay-patience`` evals passed without a new best, unless that
        would go below the floor. The new rate when it decayed; it takes effect on the
        next :meth:`step`."""
        config = self._config
        if config.lr_decay_patience is None or evals_since_best < config.lr_decay_patience:
            return None
        if config.lr * config.lr_decay_factor ** (self.decays_taken + 1) < lr_floor(config):
            return None
        self.decays_taken += 1
        return self.current


def inherited_decays(checkpoint: AgentCheckpoint, lr: float) -> int:
    """The decays a resumed run continues from: the checkpoint's, unless ``--lr`` names
    another rate, which starts annealing again. An absent ``--lr`` resolves to the
    recorded one."""
    return checkpoint.lr_decay_count if checkpoint.training_config["lr"] == lr else 0


@dataclass
class TrainingProgress:
    """A run's best validation loss, where it was reached, and the evals since."""

    start_epoch: int = 0
    best_validation_loss: float = float("inf")
    #: The best model's file; None while no eval of this run set a best.
    best_path: Path | None = None
    evals_since_best: int = 0
    #: The epoch and step of the best eval.
    best_at: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self.best_at = (self.start_epoch, 0)

    def record(self, loss: float, epoch: int, step: int) -> bool:
        """Count one eval's ``loss``; True when it is a new best."""
        new_best = loss < self.best_validation_loss
        if new_best:
            self.best_validation_loss = loss
            self.best_at = (epoch, step)
            self.evals_since_best = 0
        else:
            self.evals_since_best += 1
        return new_best
