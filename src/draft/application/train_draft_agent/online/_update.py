"""The gen-3 single-term GRPO loss and the one shuffled pass a round takes over
its own fresh batch (FR-010, FR-011).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from draft.application.train_draft_agent._examples import length_bucketed_batches
from draft.application.train_draft_agent._schedule import LearningRate
from draft.application.train_draft_agent.online._examples import _Batch, _collate
from draft.application.train_draft_agent.online._round_loader import RoundBatch
from draft.domain.agent_model import DraftAgentModel
from run_files.torch_training import clip_per_group, masked_log_softmax

# --------------------------------------------------------------------------- #
# Loss (data-model §5, FR-010)
# --------------------------------------------------------------------------- #

def _compute_loss(
    model: DraftAgentModel, batch: _Batch, temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``-mean(A · logπ_T(a|s))`` over the batch. Returns ``(loss, policy_logits)``.

    The single term: no critic/value regression, no GAE, no KL penalty, no
    entropy bonus. The critic head is forwarded (the model returns it) and
    discarded, so it receives no gradient and is carried through the run
    unchanged (FR-027).
    """
    policy_logits, _critic = model(batch.picks)
    logp = masked_log_softmax(policy_logits / temperature, batch.picks.pack_mask)
    taken = logp.gather(1, batch.action_token.unsqueeze(1)).squeeze(1)
    loss = -(batch.advantage * taken).mean()
    return loss, policy_logits


# --------------------------------------------------------------------------- #
# The one-pass update (FR-011, research D8)
# --------------------------------------------------------------------------- #

@dataclass
class UpdateResult:
    """What one round's pass over its own fresh batch produced."""

    policy_loss: float = 0.0
    grad_norm: float = 0.0
    steps: int = 0


@dataclass(frozen=True)
class Learner:
    """The live model with the optimizer and learning rate that step it, once per minibatch."""

    model: DraftAgentModel
    optimizer: torch.optim.Optimizer
    rate: LearningRate


@dataclass(frozen=True)
class UpdateSettings:
    """How a round's pass is taken: the policy temperature, minibatch size, clip and device."""

    temperature: float
    batch_size: int
    max_grad_norm: float
    device: torch.device


def run_update_pass(
    learner: Learner,
    batch: RoundBatch,
    *,
    settings: UpdateSettings,
    rng: random.Random,
) -> UpdateResult:
    """One shuffled, length-bucketed pass over the round's learner picks.

    Exactly one epoch — the batch is then discarded and never revisited
    (FR-011). The mild within-pass off-policyness (later minibatches see
    already-stepped weights) is the accepted trade-off for getting enough
    gradient steps out of a round; ``KL(prev‖new)`` in the movement diagnostics
    exists to size it.
    """
    result = UpdateResult()
    if not batch.examples:
        return result

    model, optimizer = learner.model, learner.optimizer
    model.train()
    minibatches = length_bucketed_batches(batch.examples, settings.batch_size, rng)
    loss_sum = 0.0
    norm_sum = 0.0
    for chunk in minibatches:
        collated = _collate(chunk, batch.table, settings.device)
        loss, _ = _compute_loss(model, collated, settings.temperature)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Pre-clip norms are the movement signal; post-clip ones are bounded by
        # max_grad_norm and carry no shape information.
        norms = clip_per_group(optimizer, max_norm=settings.max_grad_norm)
        optimizer.step()
        learner.rate.step()
        loss_sum += float(loss.detach())
        norm_sum += max(norms.values()) if norms else 0.0
        result.steps += 1

    if result.steps:
        result.policy_loss = loss_sum / result.steps
        result.grad_norm = norm_sum / result.steps
    return result
