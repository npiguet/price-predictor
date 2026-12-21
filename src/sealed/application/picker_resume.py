"""The ``train-picker`` start: a fresh picker, a resumed run or a start from a
starting checkpoint (another picker's checkpoint), its optimizer and its reference picker.

The reference picker is the ``--picker-checkpoint`` a run started from. A
resumed run inherits that path from its checkpoint's ``training_config`` like
every other path, so it keeps penalising drift from the same reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from sealed.domain.deck_picker import DeckPicker
from sealed.infrastructure.picker_store import PickerStore

if TYPE_CHECKING:
    from sealed.application.train_picker import TrainPickerConfig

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


def _reference_state(
    config: TrainPickerConfig, store: PickerStore,
) -> dict[str, Any] | None:
    """The weights of the run's ``--picker-checkpoint`` when the KL penalty is
    on, else None."""
    if config.kl_coef == 0 or config.picker_checkpoint is None:
        return None
    return store.load_checkpoint(config.picker_checkpoint).model_state_dict


@dataclass
class _PickerResume:
    model: DeckPicker
    start_epoch: int
    best_validation_reward: float
    optimizer_state: dict[str, Any] | None
    reference_state: dict[str, Any] | None  # the KL penalty's reference picker


def _resume_or_build_picker(
    config: TrainPickerConfig, store: PickerStore, embedding_dim: int,
) -> _PickerResume:
    if config.resume is not None:
        ckpt = store.load_checkpoint(config.resume)
        _check_picker_width(
            _CheckpointWidth(
                ckpt.config.embedding_dim, f"--resume {config.resume}", _PICKER_REMEDY,
            ),
            embedding_dim, config.card_embeddings_path or config.cards_path,
        )
        model = DeckPicker(ckpt.config)
        model.load_state_dict(ckpt.model_state_dict)
        return _PickerResume(
            model=model,
            start_epoch=ckpt.epoch + 1,
            best_validation_reward=ckpt.best_validation_reward,
            optimizer_state=ckpt.optimizer_state_dict or None,
            reference_state=_reference_state(config, store),
        )

    if config.picker_checkpoint is not None:
        ckpt = store.load_checkpoint(config.picker_checkpoint)
        _check_picker_width(
            _CheckpointWidth(
                ckpt.config.embedding_dim,
                f"--picker-checkpoint {config.picker_checkpoint}",
                _PICKER_REMEDY,
            ),
            embedding_dim, config.card_embeddings_path or config.cards_path,
        )
        model = DeckPicker(ckpt.config)
        model.load_state_dict(ckpt.model_state_dict)
        return _PickerResume(
            model=model,
            start_epoch=0,
            best_validation_reward=float("-inf"),
            optimizer_state=None,
            reference_state=_reference_state(config, store),
        )

    model = DeckPicker(config.picker_config(embedding_dim))
    return _PickerResume(
        model=model,
        start_epoch=0,
        best_validation_reward=float("-inf"),
        optimizer_state=None,
        reference_state=None,
    )


def _build_optimizer(
    model: DeckPicker, config: TrainPickerConfig,
) -> torch.optim.Optimizer:
    groups = [{"params": list(model.parameters()), "lr": config.lr, "name": "picker"}]
    return torch.optim.AdamW(groups)


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


def _restored_optimizer(
    picker: DeckPicker, config: TrainPickerConfig, resume: _PickerResume,
    device: torch.device,
) -> torch.optim.Optimizer:
    """The picker's optimizer, with a resumed run's state moved to ``device``."""
    optimizer = _build_optimizer(picker, config)
    if resume.optimizer_state:
        optimizer.load_state_dict(resume.optimizer_state)
        _move_optimizer_state(optimizer, device)
    return optimizer


def _reference_picker(
    config: TrainPickerConfig, resume: _PickerResume, picker: DeckPicker,
    device: torch.device,
) -> DeckPicker | None:
    """The frozen reference picker the KL penalty pulls toward, or None."""
    reference: DeckPicker | None = None
    if config.kl_coef != 0 and resume.reference_state is not None:
        reference = DeckPicker(picker.config)
        reference.load_state_dict(resume.reference_state)
        reference.eval()
        reference.to(device)
    return reference
