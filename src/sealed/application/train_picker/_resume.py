"""The ``train-picker`` start: a fresh picker, a resumed run or a start from a
starting checkpoint (another picker's checkpoint), its optimizer and its reference picker.

The reference picker is the ``--picker-checkpoint`` a run started from. A
resumed run inherits that path from its checkpoint's ``training_config`` like
every other path, so it keeps penalising drift from the same reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from sealed.domain.deck_picker import DeckPicker
from sealed.infrastructure.checkpoints import (
    TrainingCheckpoint,
    load_picker,
    load_training_checkpoint,
)

if TYPE_CHECKING:
    from sealed.application.train_picker._run import TrainPickerConfig

_PICKER_REMEDY = (
    "Re-run `sealed encode-cards` with the encoder this picker was trained on, "
    "or start a fresh picker (drop --resume)."
)
_SCORER_REMEDY = (
    "Train that scorer on the current card embeddings or choose another checkpoint."
)


@dataclass(frozen=True)
class _CheckpointWidth:
    """The card-embedding width a checkpoint expects, the flag that named the
    checkpoint, and what to do when the stored card embeddings differ."""

    dim: int
    source: str
    remedy: str


def _check_picker_width(
    checkpoint: _CheckpointWidth, embedding_dim: int, cards_path: Path,
) -> None:
    if checkpoint.dim != embedding_dim:
        raise ValueError(
            f"{checkpoint.source} expects {checkpoint.dim}-wide card embeddings, but the "
            f"stored card embeddings under {cards_path} are {embedding_dim}-wide. "
            f"{checkpoint.remedy}"
        )


@dataclass
class _PickerResume:
    """The picker a run starts with, the epoch and best validation reward it
    starts at, and the ``--resume`` checkpoint it continues (None on a fresh
    picker and on a ``--picker-checkpoint`` start, which reset the run)."""

    model: DeckPicker
    start_epoch: int = 0
    best_validation_reward: float = float("-inf")
    resumed: TrainingCheckpoint[DeckPicker] | None = None


def _checked_picker(
    checkpoint: TrainingCheckpoint[DeckPicker], source: str, embedding_dim: int,
    embeddings_dir: Path,
) -> DeckPicker:
    """The checkpoint's picker, refused when it expects card embeddings of
    another width than the stored ones."""
    picker = checkpoint.model
    _check_picker_width(
        _CheckpointWidth(picker.config.embedding_dim, source, _PICKER_REMEDY),
        embedding_dim, embeddings_dir,
    )
    return picker


def _resume_or_build_picker(
    config: TrainPickerConfig, embedding_dim: int, embeddings_dir: Path,
) -> _PickerResume:
    if config.resume is not None:
        checkpoint = load_training_checkpoint(config.resume, DeckPicker)
        picker = _checked_picker(
            checkpoint, f"--resume {config.resume}", embedding_dim, embeddings_dir,
        )
        return _PickerResume(
            picker, checkpoint.next_epoch, checkpoint.best, resumed=checkpoint,
        )
    if config.picker_checkpoint is not None:
        return _PickerResume(_checked_picker(
            load_training_checkpoint(config.picker_checkpoint, DeckPicker),
            f"--picker-checkpoint {config.picker_checkpoint}", embedding_dim, embeddings_dir,
        ))
    return _PickerResume(DeckPicker(config.picker_config(embedding_dim)))


def _build_optimizer(
    model: DeckPicker, config: TrainPickerConfig,
) -> torch.optim.Optimizer:
    groups = [{"params": list(model.parameters()), "lr": config.lr, "name": "picker"}]
    return torch.optim.AdamW(groups)


def _restored_optimizer(
    picker: DeckPicker, config: TrainPickerConfig, resume: _PickerResume,
    device: torch.device,
) -> torch.optim.Optimizer:
    """The picker's optimizer, with a resumed run's state on ``device``."""
    optimizer = _build_optimizer(picker, config)
    if resume.resumed is not None:
        resume.resumed.restore(optimizer, device)
    return optimizer


def _reference_picker(config: TrainPickerConfig, device: torch.device) -> DeckPicker | None:
    """The frozen reference picker the KL penalty pulls toward, the run's
    ``--picker-checkpoint``; None when the penalty is off or the run names none."""
    if config.kl_coef == 0 or config.picker_checkpoint is None:
        return None
    return load_picker(config.picker_checkpoint, device)
