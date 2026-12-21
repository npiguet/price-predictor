"""The gen-3 checkpoint payload: gen-1 format, the critic carried through, and the
self-describing ``rl_metadata`` (data-model §8, FR-027/FR-028).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from draft.domain.draft_agent_model import DraftAgentModel
from draft.infrastructure.draft_agent_store import DraftAgentSnapshot, DraftAgentStore

if TYPE_CHECKING:
    from draft.application.train_draft_agent_online import TrainDraftAgentOnlineConfig


# --------------------------------------------------------------------------- #
# Checkpoint payload (data-model §8, FR-027/FR-028)
# --------------------------------------------------------------------------- #

def _stringify(value: Any) -> Any:
    """Recursively render Paths as strings so the config survives torch.save."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _stringify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stringify(item) for item in value]
    return value


def base_generation(rl_metadata: dict[str, Any] | None) -> int:
    """The starting checkpoint's lineage counter (gen-1 checkpoints carry none)."""
    if not rl_metadata:
        return 1
    return int(rl_metadata.get("generation", 1))


def build_rl_metadata(
    config: TrainDraftAgentOnlineConfig, generation: int, lr_decay_count: int = 0,
) -> dict[str, Any]:
    """Gen-3's self-describing metadata — no critic/GAE/KL/entropy knobs exist.

    ``lr`` is the **base** rate, not the annealed value; ``lr_decay_count``
    records how far the run annealed (effective LR =
    ``lr × lr_decay_factor ** lr_decay_count``). The count is provenance only and
    is never read back — gen-3 has no ``--resume``, so restarting from a snapshot
    deliberately re-runs warmup and resets both the moments and the decay
    position (research D13).
    """
    return {
        "generation": generation + 1,
        "base_checkpoint": str(config.learner_checkpoint),
        "algorithm": "online-grpo",
        "lr": config.lr,
        # The learner's own, kept under its gen-2-era name for readers that
        # expect a single scalar; the map beside it records the whole field, so
        # a checkpoint states the conditions its margins were measured under.
        "rollout_temperature": config.rollout_temperature,
        "agent_temperatures": dict(config.agent_temperatures or {}),
        "drafts_per_round": config.drafts_per_round,
        "lr_decay_count": lr_decay_count,
    }


@dataclass(frozen=True)
class CheckpointSource:
    """What every checkpoint of one run is written from: the store, the live model
    and its optimizer, the run's config, the starting checkpoint and its lineage counter."""

    store: DraftAgentStore
    model: DraftAgentModel
    optimizer: torch.optim.Optimizer
    config: TrainDraftAgentOnlineConfig
    starting_checkpoint: Any
    generation: int


@dataclass(frozen=True)
class CheckpointStamp:
    """How far the run had got when a checkpoint is written: the rounds completed
    and the LR decays taken."""

    rounds: int
    lr_decay_count: int = 0


def _write_checkpoint(source: CheckpointSource, stamp: CheckpointStamp, path: Path) -> None:
    """Write one gen-1-format checkpoint carrying the critic head unchanged.

    ``best_validation_loss`` is ``inf`` because no validation set exists (FR-026), and
    ``critic_mean``/``critic_std`` are copied verbatim from the starting checkpoint so the
    (untrained) critic still de-standardizes to raw scorer-score space.
    """
    starting_checkpoint, config = source.starting_checkpoint, source.config
    source.store.save_checkpoint(
        DraftAgentSnapshot(
            source.model, source.optimizer, stamp.rounds, float("inf"), starting_checkpoint.config,
            critic_mean=starting_checkpoint.critic_mean, critic_std=starting_checkpoint.critic_std,
            training_config=_stringify(asdict(config)), lr_decay_count=stamp.lr_decay_count,
            rl_metadata=build_rl_metadata(config, source.generation, stamp.lr_decay_count),
        ),
        path,
    )
