"""What a ``train-scorer`` run starts from: a ``--resume`` checkpoint, a
``--scorer-checkpoint`` starting checkpoint or a fresh scorer, each checked against
the width of the stored card embeddings, and the AdamW optimizer over the scorer's
(and in Phase B the encoder's) parameter groups."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.checkpoints import TrainingCheckpoint, load_training_checkpoint

if TYPE_CHECKING:
    from sealed.application.train_scorer._run import TrainScorerConfig


@dataclass
class ResumeState:
    """The scorer a run starts with, the epoch and best scorer accuracy it
    starts at, and the ``--resume`` checkpoint it continues (None on a fresh
    scorer and on a ``--scorer-checkpoint`` start, which reset the run)."""

    model: DeckScorer
    start_epoch: int = 0
    best_scorer_accuracy: float = -1.0
    resumed: TrainingCheckpoint[DeckScorer] | None = None


def _check_scorer_width(
    checkpoint_d_model: int, embedding_dim: int, source: str, cards_path: Path,
) -> None:
    """Raise if a loaded scorer expects a different card-embedding width than
    the stored card embeddings currently provide — almost always a sign they
    was re-encoded with a different encoder than the scorer was trained on."""
    if checkpoint_d_model != embedding_dim:
        raise ValueError(
            f"{source} expects {checkpoint_d_model}-wide card embeddings, but "
            f"stored card embeddings under {cards_path} are {embedding_dim}-wide. "
            "Re-run `sealed encode-cards` with the encoder this scorer was "
            "trained on, or start a fresh scorer (drop --scorer-checkpoint)."
        )


def _resumed(config: TrainScorerConfig, embedding_dim: int, embeddings_dir: Path) -> ResumeState:
    """Continue the ``--resume`` checkpoint's run. Cross-phase resume MUST
    raise per FR-004 (the CLI catches that earlier; this is the second layer
    of defense)."""
    assert config.resume is not None
    checkpoint = load_training_checkpoint(config.resume, DeckScorer)
    if checkpoint.phase != config.phase:
        raise ValueError(
            f"--resume {config.resume} is a Phase {checkpoint.phase} checkpoint "
            f"but --card-encoder-lr {config.card_encoder_lr} requests Phase "
            f"{config.phase}. Use --scorer-checkpoint to start a fresh "
            "Phase B run from a Phase A checkpoint."
        )
    model = checkpoint.model
    _check_scorer_width(
        model.config.d_model, embedding_dim, f"--resume {config.resume}", embeddings_dir,
    )
    return ResumeState(
        model, checkpoint.next_epoch, checkpoint.best, resumed=checkpoint,
    )


def _resume_or_build_model(
    config: TrainScorerConfig, embedding_dim: int, embeddings_dir: Path,
) -> ResumeState:
    """Build the scorer model and decide what to seed it (and the encoder)
    from. ``embedding_dim`` is the width of the stored card embeddings under
    ``embeddings_dir``; a fresh scorer is sized to it, and a loaded scorer is
    validated against it. A ``--scorer-checkpoint`` start takes the scorer's
    weights only: its encoder comes from ``--encoder-checkpoint``."""
    if config.resume is not None:
        return _resumed(config, embedding_dim, embeddings_dir)
    if config.scorer_checkpoint is not None:
        model = load_training_checkpoint(config.scorer_checkpoint, DeckScorer).model
        _check_scorer_width(
            model.config.d_model, embedding_dim,
            f"--scorer-checkpoint {config.scorer_checkpoint}", embeddings_dir,
        )
        return ResumeState(model)
    return ResumeState(DeckScorer(config.scorer_config(d_model=embedding_dim)))


def _build_optimizer(
    model: DeckScorer,
    config: TrainScorerConfig,
    encoder: torch.nn.Module | None = None,
) -> torch.optim.Optimizer:
    """Build an AdamW optimizer.

    Phase A: a single ``"scorer"`` parameter group at ``config.lr``.
    Phase B (``encoder`` supplied): two groups — scorer at ``config.lr`` and
    encoder at ``config.card_encoder_lr`` — for per-group clipping (FR-005a, FR-008).
    The ``"name"`` key on each group is ignored by AdamW but read by
    ``_train_one_epoch`` to label the per-group gradient norm.
    """
    groups: list[dict[str, Any]] = [
        {"params": list(model.parameters()), "lr": config.lr, "name": "scorer"},
    ]
    if encoder is not None:
        groups.append(
            {"params": list(encoder.parameters()), "lr": config.card_encoder_lr,
             "name": "encoder"},
        )
    return torch.optim.AdamW(groups)
