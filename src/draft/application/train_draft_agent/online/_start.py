"""The gen-3 online run's startup steps: seeding, the learner and its two
diagnostic references, the optimizer with its LR schedule, and the pick services
(FR-002, FR-025, research D5, D17).

Each step runs once, in the order :class:`TrainDraftAgentOnlineUseCase` calls it;
the order is load-bearing, because building a model draws from the torch RNG
that :func:`seed_run` seeds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from draft.application.train_draft_agent._schedule import LearningRate
from draft.application.train_draft_agent.online._config_validation import (
    check_embedding_width,
    validate_config,
)
from draft.application.train_draft_agent.online._diagnostics import SweepPolicies
from draft.application.train_draft_agent.online._update import Learner
from draft.domain.agent_model import DraftAgentModel
from draft.infrastructure.agent_checkpoints import load_checkpoint
from run_files.torch_training import select_device

if TYPE_CHECKING:
    from draft.application.train_draft_agent.online._run import TrainDraftAgentOnlineConfig
    from draft.infrastructure.agent_checkpoints import AgentCheckpoint


@dataclass(frozen=True)
class SeededRun:
    """A validated config's anchor and learner temperature, with the run's seeded RNG."""

    anchor: str
    temperature: float
    rng: random.Random


def seed_run(config: TrainDraftAgentOnlineConfig) -> SeededRun:
    """Validate the config, then seed torch, numpy and the run's own RNG."""
    anchor = validate_config(config)
    temperature = float(config.rollout_temperature)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    rng = random.Random(config.seed)
    return SeededRun(anchor=anchor, temperature=temperature, rng=rng)


@dataclass(frozen=True)
class LoadedLearner:
    """The learner's starting checkpoint, the embedding width it was checked against, the
    device, and the policies built from it."""

    starting_checkpoint: AgentCheckpoint
    embedding_dim: int
    device: torch.device
    policies: SweepPolicies


def load_learner(config: TrainDraftAgentOnlineConfig) -> LoadedLearner:
    """Load the learner: the model the loop optimises AND the model that drafts."""
    checkpoint = load_checkpoint(config.learner_checkpoint)
    embedding_dim = check_embedding_width(checkpoint.config, config)
    device = select_device()
    return LoadedLearner(
        checkpoint, embedding_dim, device,
        # Built in this order: each build draws from the torch RNG.
        SweepPolicies(
            model=checkpoint.model.to(device).eval(),
            # πₖ, reloaded before every update.
            prev_model=checkpoint.frozen_copy().to(device),
            # π₀ for the cumulative KL: the learner's own starting checkpoint. Not the
            # anchor, a different checkpoint whenever --learner and --frozen differ
            # (research D17).
            init_model=checkpoint.frozen_copy().to(device),
        ),
    )


def build_optimisation(
    config: TrainDraftAgentOnlineConfig, model: DraftAgentModel,
) -> Learner:
    """``model`` with the optimizer and learning rate that step it.

    One warmup at the start of the run, then constant: never rebuilt per round, so the
    rate and the optimizer moments are continuous across rounds (FR-025). An online run
    has no total step count, so its warmup is given in optimizer steps (D15).
    """
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": config.lr, "name": "agent"}],
    )
    rate = LearningRate(optimizer, config, warmup_steps=config.warmup_steps)
    return Learner(model=model, optimizer=optimizer, rate=rate)


def build_pick_services(
    config: TrainDraftAgentOnlineConfig, loaded: LoadedLearner, locator: Any,
    temperature: float,
) -> dict[str, Any]:
    """One pick service per frozen label, then the learner's, served by the live model.

    Per-label pick modes (research D5), read straight off --agent-temp: a
    label it names samples at that T, a label it omits plays argmax, its
    best. Argmax is the default because a draft allocates one fixed pool of
    cards, so a card a frozen agent wrongly declines does not vanish — it
    flows downstream to its podmates. A sampled field hands the learner
    cards a properly-playing agent would have kept, making the training
    field weak in exactly the dimension drafting is about, and unlike the
    evaluation field, where every agent plays argmax. Naming a frozen label
    anyway buys pod diversity at that price; the operator decides.
    """
    from draft.application.agent_pick_service import AgentPickService, Picking

    services = {}
    for index, (label, path) in enumerate(sorted(config.frozen.items())):
        frozen_temperature = config.temperature_for(label)
        services[label] = AgentPickService(
            path, locator, device=loaded.device,
            picking=Picking(
                "sample" if frozen_temperature > 0 else "argmax",
                temperature=frozen_temperature or 1.0,
                # A distinct stream per sampled agent: sharing the learner's seed
                # would couple the field's exploration to the learner's.
                seed=config.seed + 1 + index if frozen_temperature > 0 else None,
            ),
        )
    services[config.learner_label] = AgentPickService.from_model(
        loaded.policies.model, locator, device=loaded.device,
        picking=Picking("sample", temperature=temperature, seed=config.seed),
    )
    return services
