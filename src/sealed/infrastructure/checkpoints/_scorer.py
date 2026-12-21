"""The deck scorer's checkpoints (.pt files): the two a training run keeps,
and a saved one read back as the scorer it holds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import torch.nn as nn
import torch.optim

from price_predictor.infrastructure.torch_checkpoint import (
    load_checkpoint,
    required_entry,
    save_checkpoint,
)
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.checkpoints._encoder import (
    build_card_encoder,
    require_sealed_encoder_entries,
)
from sealed.infrastructure.checkpoints._optimizer import restore_optimizer

_RETRAIN = "Train the deck scorer again with `train-scorer`."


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


class ScorerCheckpoint:
    """A scorer checkpoint read from disk: the scorer it holds, where its run
    stood, and what the run was configured with.

    ``phase`` is ``"B"`` for a checkpoint of an encoder fine-tuning run, which
    carries its card encoder, and ``"A"`` otherwise.
    """

    def __init__(self, payload: dict[str, Any], config: ScorerConfig, path: Path) -> None:
        self._config = config
        self._scorer_state: dict[str, Any] = payload["model_state_dict"]
        self._optimizer_state: dict[str, Any] | None = payload.get("optimizer_state_dict")
        self._encoder_state: dict[str, Any] | None = payload.get("encoder_state_dict")
        self._encoder_config: dict[str, Any] | None = payload.get("encoder_config")
        #: The epoch a run resumed from this checkpoint starts at.
        self.next_epoch: int = payload["epoch"] + 1
        self.best_scorer_accuracy: float = required_entry(
            payload, "best_scorer_accuracy", path, _RETRAIN,
        )
        #: The run's recorded configuration, a resumed run's flag values.
        self.training_config: dict[str, Any] = required_entry(
            payload, "training_config", path, _RETRAIN,
        )

    @property
    def phase(self) -> Literal["A", "B"]:
        return "B" if self._encoder_state is not None else "A"

    @cached_property
    def scorer(self) -> DeckScorer:
        """The scorer, built from its stored config with its weights loaded."""
        scorer = DeckScorer(self._config)
        scorer.load_state_dict(self._scorer_state)
        return scorer

    @cached_property
    def card_encoder(self) -> nn.Module | None:
        """The card encoder a Phase B checkpoint carries (a sealed or a price
        encoder), built with its weights loaded; None for Phase A."""
        if self._encoder_state is None or self._encoder_config is None:
            return None
        return build_card_encoder(self._encoder_config, self._encoder_state)

    def restore(self, optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        """Put a resumed run's optimizer back where the checkpoint left it,
        its state on ``device``."""
        restore_optimizer(optimizer, self._optimizer_state, device)


def load_scorer_checkpoint(path: Path) -> ScorerCheckpoint:
    """The scorer checkpoint at ``path``. ``MissingCheckpointEntry`` names an
    entry it lacks, a part of a sealed card encoder included."""
    payload, config = load_checkpoint(path, ScorerConfig, weights_only=False)
    encoder_state = payload.get("encoder_state_dict")
    encoder_config = payload.get("encoder_config")
    if encoder_state is not None and encoder_config is not None:
        require_sealed_encoder_entries(encoder_config, encoder_state, path)
    return ScorerCheckpoint(payload, config, path)


def load_scorer(path: Path, device: torch.device | str) -> DeckScorer:
    """The scorer at ``path``, ready for inference: in ``eval()`` mode, on
    ``device``."""
    return load_scorer_checkpoint(path).scorer.eval().to(device)
