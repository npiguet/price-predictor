"""Training use case for the deck picker.

REINFORCE-from-random-init against the training scorer, with a per-pool
empirical-mean baseline, an entropy bonus on a validation-reward-driven decay
schedule, and a pool-quality head that predicts a pool's mean picker reward (spec 017).

shared-trainer (resolved, spec 018): four trainers now share the resume /
starting-checkpoint / best-vs-latest persistence / fail-fast width-check / early-stop
scaffolding — ``train_encoder``, ``train_scorer``, ``train_picker``, and
``draft.application.train_draft_agent`` (supervised CE + MC-regression MSE).
The fourth arrival was *not* REINFORCE-style (the original extraction trigger),
and it diverges yet again on dataset shape (per-(draft,seat,pick) typed-token
states) and on carrying two heads over two seat-subsets. The genuinely
identical pieces remain small and stable — the warmup ``LambdaLR`` lambda and
the per-group ``clip_grad_norm_`` — while loss/metric/validation bodies differ across
all four. Decision (re-evaluated in specs/018-draft-agent, research §Third-
instance check): **defer extraction**; a generic loop over four loss/metric/
shape variants would be speculative coupling (Simplicity-First). Each trainer
copies the two small helpers by following the pattern.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sealed.application.picker_pools import PreparedPool, _prepare_pools, _split_pools
from sealed.application.picker_resume import (
    _SCORER_REMEDY,
    _check_picker_width,
    _CheckpointWidth,
    _reference_picker,
    _restored_optimizer,
    _resume_or_build_picker,
)
from sealed.application.picker_scoring import _select_device
from sealed.application.picker_training_loop import PickerTrainingLoop, _log
from sealed.application.picker_training_run import (
    BestSoFar,
    CheckpointTargets,
    TrainingModels,
    TrainingRun,
)
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_scorer import DeckScorer
from sealed.domain.deck_search import NONLAND_DECK_SIZE
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator
from sealed.infrastructure.picker_store import PickerStore
from sealed.infrastructure.pool_file_reader import parse_pools
from sealed.infrastructure.scorer_store import ScorerStore

RANDOM_SEED = 42  # hardcoded (FR-018); governs init, shuffle, sampling, split.


@dataclass
class TrainPickerConfig:
    pools_path: Path
    scorer_checkpoint: Path
    cards_path: Path
    checkpoint_dir: Path
    auditor_scorer_checkpoint: Path | None = None
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None
    resume: Path | None = None
    picker_checkpoint: Path | None = None
    d_model: int | None = None
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int | None = None
    dropout: float = 0.0
    pool_quality_weight: float = 0.1
    normalize_advantage: bool = False
    objective: str = "reinforce"
    topk: int = 16
    batch_size: int = 16
    n_samples: int = 64
    temperature: float = 1.0
    entropy_coef: float = 0.01
    entropy_decay_after: int = 5
    lr: float = 3e-4
    max_grad_norm: float = 1.0
    epochs: int = 100
    validation_fraction: float = 0.2
    patience: int = 10
    evals_per_epoch: int = 1
    kl_coef: float = 0.0

    def picker_config(self, embedding_dim: int) -> DeckPickerConfig:
        """Build the architecture config for a fresh picker sized to the stored card embeddings."""
        return DeckPickerConfig(
            embedding_dim=embedding_dim,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            dropout=self.dropout,
        )


def _build_training_config(config: TrainPickerConfig) -> dict[str, Any]:
    """Flatten ``TrainPickerConfig`` to a JSON-friendly dict (Path -> str)."""
    raw = asdict(config)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in raw.items()}


@dataclass
class TrainPickerResult:
    model: DeckPicker
    best_validation_reward: float
    best_epoch: int
    best_path: Path


def _prepare_training_pools(
    config: TrainPickerConfig, scorer: DeckScorer,
) -> tuple[list[PreparedPool], Path]:
    """Every usable pool, and the embeddings root they were read from; refuse
    a pools file with none, or card embeddings the scorer's width does not match."""
    locator = ConvertedCardLocator(
        config.cards_path, card_embeddings_path=config.card_embeddings_path,
    )
    prepared = _prepare_pools(parse_pools(config.pools_path), locator)
    if not prepared:
        raise ValueError(
            f"No usable pools in {config.pools_path} (every pool had fewer "
            f"than {NONLAND_DECK_SIZE} embeddable cards under {locator.card_embeddings_dir})."
        )
    cache_width = prepared[0].dim
    _check_picker_width(
        _CheckpointWidth(
            scorer.config.d_model, f"--scorer-checkpoint {config.scorer_checkpoint}",
            _SCORER_REMEDY,
        ),
        cache_width, locator.card_embeddings_dir,
    )
    return prepared, locator.card_embeddings_dir


def _load_auditor(
    config: TrainPickerConfig, device: torch.device, cache_width: int,
    card_embeddings_dir: Path,
) -> DeckScorer | None:
    """The auditor scorer when one is configured, checked against the
    card embeddings' width; else None."""
    if config.auditor_scorer_checkpoint is None:
        return None
    auditor = ScorerStore().load_model(config.auditor_scorer_checkpoint, device)
    _check_picker_width(
        _CheckpointWidth(
            auditor.config.d_model,
            f"--auditor-scorer-checkpoint {config.auditor_scorer_checkpoint}",
            _SCORER_REMEDY,
        ),
        cache_width, card_embeddings_dir,
    )
    _log("Auditor scorer loaded; auditor-scorer audit enabled")
    return auditor


def _checkpoint_targets(config: TrainPickerConfig, store: PickerStore) -> CheckpointTargets:
    """The run directory, created, with its ``latest`` and timestamped best."""
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    latest_path = config.checkpoint_dir / "latest.pt"
    best_path = config.checkpoint_dir / f"best_{timestamp}.pt"
    return CheckpointTargets(store, latest_path, best_path, _build_training_config(config))


class TrainPickerUseCase:
    """Train a deck picker via REINFORCE against the training scorer."""

    def execute(self, config: TrainPickerConfig) -> TrainPickerResult:
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        device = _select_device()
        store = PickerStore()

        t0 = time.monotonic()
        scorer = ScorerStore().load_model(config.scorer_checkpoint, device)
        embedding_dim = scorer.config.d_model
        _log(f"Loaded training scorer (d_model={embedding_dim}) on {device}")

        prepared, card_embeddings_dir = _prepare_training_pools(config, scorer)
        auditor = _load_auditor(config, device, prepared[0].dim, card_embeddings_dir)

        validation_pools, training_pools = _split_pools(prepared, config.validation_fraction)
        _log(
            f"Pools ready: {len(training_pools)} training + {len(validation_pools)} validation "
            f"({time.monotonic() - t0:.1f}s)"
        )

        resume = _resume_or_build_picker(config, store, embedding_dim)
        picker = resume.model.to(device)
        optimizer = _restored_optimizer(picker, config, resume, device)
        reference = _reference_picker(config, resume, picker, device)
        run = TrainingRun(
            models=TrainingModels(picker, scorer, auditor, reference, optimizer),
            config=config, device=device,
            training_pools=training_pools, validation_pools=validation_pools,
            checkpoints=_checkpoint_targets(config, store),
            rng=random.Random(RANDOM_SEED), start_epoch=resume.start_epoch,
        )
        best = BestSoFar(resume.best_validation_reward, resume.start_epoch)
        last_epoch = PickerTrainingLoop(run, best).train()

        best_path = run.checkpoints.best_path
        _log(
            f"Done (last epoch {last_epoch}). Best validation_reward={best.reward:.4f} "
            f"at epoch {best.epoch}; best checkpoint: {best_path}"
        )
        return TrainPickerResult(picker, best.reward, best.epoch, best_path)
