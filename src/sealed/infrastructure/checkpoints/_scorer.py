"""The two checkpoints (.pt files) a deck scorer's training run keeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch.nn as nn
import torch.optim

from price_predictor.infrastructure.torch_checkpoint import save_checkpoint
from sealed.domain.deck_scorer import DeckScorer


@dataclass(frozen=True)
class ScorerSnapshot:
    """A scorer training run after ``epoch``: its scorer and optimizer, the
    best scorer accuracy so far, and in Phase B (encoder fine-tuning) the card
    encoder trained beside the scorer."""

    scorer: DeckScorer
    optimizer: torch.optim.Optimizer
    epoch: int
    best_scorer_accuracy: float
    card_encoder: nn.Module | None = None


class ScorerRunFiles:
    """The two checkpoints a scorer run keeps in its directory: ``latest``,
    written after every epoch, and ``best``, written on a new best scorer
    accuracy. Each carries ``training_config``, the run's recorded configuration,
    which a resumed run reads its flags from."""

    def __init__(
        self, directory: Path, latest_name: str, best_name: str, training_config: dict[str, Any],
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._latest = directory / latest_name
        self._best = directory / best_name
        self._training_config = training_config

    def save(self, snapshot: ScorerSnapshot, *, new_best: bool) -> None:
        """Write ``snapshot`` as ``latest`` and, on a new best, as ``best``
        too: one payload for both, so a run resumed from either starts from
        the same best scorer accuracy."""
        payload: dict[str, Any] = {
            "model_state_dict": snapshot.scorer.state_dict(),
            "optimizer_state_dict": snapshot.optimizer.state_dict(),
            "epoch": snapshot.epoch,
            "best_scorer_accuracy": snapshot.best_scorer_accuracy,
            "training_config": self._training_config,
        }
        encoder = snapshot.card_encoder
        if encoder is not None:
            payload["encoder_state_dict"] = encoder.state_dict()
            payload["encoder_config"] = asdict(encoder.config)  # type: ignore[call-overload]
        save_checkpoint(self._latest, payload, snapshot.scorer.config)
        if new_best:
            save_checkpoint(self._best, payload, snapshot.scorer.config)
