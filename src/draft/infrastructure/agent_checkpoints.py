"""The draft agent's checkpoint files: what each holds, how it is named, and how an
agent is built back from one.

Every trainer writes the same file, whatever its generation, so any of them starts from
any other's. It holds the agent's weights only: never the card encoder's or the scorer's.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import torch

from draft.domain.agent_model import CriticScale, DraftAgentConfig, DraftAgentModel
from run_files import torch_checkpoint

__all__ = ["AgentCheckpoint", "RunCheckpoints", "load_agent", "load_checkpoint"]

_RETRAIN = (
    "Train the draft agent again with `train-draft-agent`, `train-draft-agent-rl` "
    "or `train-draft-agent-online`."
)

_ENTRIES = (
    "model_state_dict", "optimizer_state_dict", "epoch", "best_validation_loss",
    "critic_mean", "critic_std", "training_config", "lr_decay_count",
)


@dataclass(frozen=True)
class AgentCheckpoint:
    """One checkpoint file, as a trainer starts from it or a resumed command reads its
    flags from it.

    Building a model draws from the torch RNG, and a seeded run's draws are part of what
    it learns: :attr:`model` is built on its first use, and never for a caller that reads
    only the entries.
    """

    config: DraftAgentConfig
    optimizer_state: dict[str, Any]
    #: The epoch a resumed run continues with.
    next_epoch: int
    best_validation_loss: float
    critic_scale: CriticScale
    lr_decay_count: int
    #: The flags of the run that wrote it.
    training_config: dict[str, Any]
    #: How many training generations deep the weights are; 1 for imitation.
    generation: int
    _weights: dict[str, Any] = field(repr=False)

    @cached_property
    def model(self) -> DraftAgentModel:
        """The stored agent; the same model at every use."""
        return self._build()

    def frozen_copy(self) -> DraftAgentModel:
        """Another model with the stored weights, to compare against: in ``eval()``, with
        no gradients."""
        return self._build().eval().requires_grad_(False)

    def _build(self) -> DraftAgentModel:
        model = DraftAgentModel(self.config)
        model.load_state_dict(self._weights)
        return model


def load_checkpoint(path: Path) -> AgentCheckpoint:
    """The checkpoint at ``path``.

    Raises :class:`~run_files.torch_checkpoint.MissingCheckpointEntry`, naming the entry
    and the commands that write a current file, when it lacks one.
    """
    payload, config = torch_checkpoint.load_checkpoint(path, DraftAgentConfig)
    entries = {
        name: torch_checkpoint.required_entry(payload, name, path, _RETRAIN) for name in _ENTRIES
    }
    return AgentCheckpoint(
        config=config,
        optimizer_state=entries["optimizer_state_dict"],
        next_epoch=entries["epoch"] + 1,
        best_validation_loss=entries["best_validation_loss"],
        critic_scale=CriticScale(entries["critic_mean"], entries["critic_std"]),
        lr_decay_count=entries["lr_decay_count"],
        training_config=entries["training_config"],
        # Only the RL trainers write it.
        generation=payload.get("rl_metadata", {}).get("generation", 1),
        _weights=entries["model_state_dict"],
    )


def load_agent(path: Path, device: torch.device | str) -> DraftAgentModel:
    """The agent at ``path`` for play: in ``eval()`` mode, on ``device``."""
    return load_checkpoint(path).model.eval().to(device)


class RunCheckpoints:
    """The checkpoints one training run writes in its ``config.checkpoint_dir``, created
    when missing.

    ``config``, the trainer's config dataclass, is recorded in each: a resumed run reads
    its flags from it, the architecture being ``model``'s. ``rl_metadata`` is what an RL
    trainer records of its generation.
    """

    def __init__(
        self, config: Any, model: DraftAgentModel, optimizer: torch.optim.Optimizer,
        critic_scale: CriticScale,
    ) -> None:
        self._directory: Path = config.checkpoint_dir
        self._directory.mkdir(parents=True, exist_ok=True)
        #: Rewritten at every :meth:`save_latest`.
        self.latest_path = self._directory / "latest.pt"
        self._best_path = self._directory / f"{_now()}.pt"
        self._model = model
        self._optimizer = optimizer
        self._critic_scale = critic_scale
        # A run started from ``--checkpoint`` takes no architecture flags: its config holds
        # their defaults, the model what is really trained.
        architecture = asdict(model.config)
        self._training_config = _recorded({
            name: architecture.get(name, value) for name, value in asdict(config).items()
        })

    def save_latest(
        self, epoch: int, best_loss: float, lr_decays: int,
        rl_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """The run as it stands after ``epoch``, in ``latest.pt``."""
        return self._save(self.latest_path, epoch, best_loss, self._extra(lr_decays, rl_metadata))

    def save_best(
        self, epoch: int, best_loss: float, lr_decays: int,
        rl_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """The run's best model so far, in the one file named for the run's start."""
        return self._save(self._best_path, epoch, best_loss, self._extra(lr_decays, rl_metadata))

    def save_snapshot(
        self, epoch: int, lr_decays: int, rl_metadata: dict[str, Any], *, best: bool = False,
    ) -> Path:
        """A file of its own, named for this moment, from a run that has no validation loss."""
        path = self._directory / f"{'best_' if best else ''}{_now()}.pt"
        return self._save(path, epoch, float("inf"), self._extra(lr_decays, rl_metadata))

    @staticmethod
    def _extra(lr_decays: int, rl_metadata: dict[str, Any] | None) -> dict[str, Any]:
        entries: dict[str, Any] = {"lr_decay_count": lr_decays}
        if rl_metadata is not None:
            entries["rl_metadata"] = rl_metadata
        return entries

    def _save(self, path: Path, epoch: int, best_loss: float, extra: dict[str, Any]) -> Path:
        payload = {
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "epoch": epoch,
            "best_validation_loss": best_loss,
            "critic_mean": self._critic_scale.mean,
            "critic_std": self._critic_scale.std,
            "training_config": self._training_config,
            **extra,
        }
        torch_checkpoint.save_checkpoint(path, payload, self._model.config)
        return path


def _now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _recorded(value: Any) -> Any:
    """A config value in the plain types a weights-only load reads back: a ``Path`` as its
    string, a tuple as a list, at any depth."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _recorded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_recorded(item) for item in value]
    return value
