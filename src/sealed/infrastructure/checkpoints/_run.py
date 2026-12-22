"""The two checkpoints (.pt files) a training run of the deck scorer or the
deck picker keeps in its run directory."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch.nn as nn
import torch.optim

from price_predictor.infrastructure.torch_checkpoint import save_checkpoint
from sealed.infrastructure.checkpoints._kinds import kind_of
from sealed.infrastructure.trainer_resume import recorded_config


def _recorded(config: Any, model: nn.Module) -> dict[str, Any]:
    """``config`` as a run's checkpoints record it, its architecture entries
    (those named like a field of the model's own config) holding the
    architecture of ``model``.

    A fresh model was built from those entries; a model loaded from a
    starting checkpoint was not, and the trainer's architecture flags,
    refused beside that checkpoint, hold their defaults. Recording the
    model's keeps the record true to the weights saved beside it, for the
    run and for every run resumed from it."""
    architecture = asdict(model.config)  # type: ignore[call-overload]
    return {
        name: architecture.get(name, value) for name, value in recorded_config(config).items()
    }


class RunCheckpoints:
    """The two checkpoints a run keeps in its ``config.checkpoint_dir``,
    created when missing: ``latest``, written at every save, and ``best``,
    written on a new best validation metric. Each carries ``training_config``,
    the run's ``config`` as recorded, which a resumed run reads its flags from;
    its architecture entries are those of ``model``.

    The run is a scorer's or a picker's by the ``model`` it trains; a scorer's
    Phase B run (encoder fine-tuning) also gives the ``card_encoder`` trained
    beside the scorer, which its checkpoints carry. The files are named
    inside: a scorer's for its architecture, the run's learning rates and
    margin weighting, a picker's best for the time the run started.
    """

    def __init__(
        self,
        config: Any,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        card_encoder: nn.Module | None = None,
    ) -> None:
        kind = kind_of(type(model))
        directory: Path = config.checkpoint_dir
        directory.mkdir(parents=True, exist_ok=True)
        latest_name, best_name = kind.file_names(config, model, card_encoder)
        self._latest = directory / latest_name
        #: Where this run's best model is written.
        self.best_path = directory / best_name
        self._best_metric = kind.best_metric
        self._model = model
        self._optimizer = optimizer
        self._card_encoder = card_encoder
        self._training_config = _recorded(config, model)

    def save(self, epoch: int, best: float, *, new_best: bool) -> None:
        """Write the run as it stands after ``epoch``, ``best`` being the
        best validation metric so far, as ``latest`` and, on a new best, as
        ``best`` too: one payload for both, so a run resumed from either
        starts from the same best."""
        payload: dict[str, Any] = {
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "epoch": epoch,
            self._best_metric: best,
            "training_config": self._training_config,
        }
        encoder = self._card_encoder
        if encoder is not None:
            payload["encoder_state_dict"] = encoder.state_dict()
            payload["encoder_config"] = asdict(encoder.config)  # type: ignore[call-overload]
        save_checkpoint(self._latest, payload, self._model.config)
        if new_best:
            save_checkpoint(self.best_path, payload, self._model.config)
