"""A device-resident batch of gen-2 RL examples and the RL loss: policy gradient,
critic MSE, entropy bonus and KL penalty (data-model §4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from draft.application.train_draft_agent._examples import BatchSource
from draft.application.train_draft_agent.rl._examples import RLExample
from draft.domain.agent_model import DraftAgentModel, PickBatch
from run_files.torch_training import kl_divergence, masked_log_softmax, policy_entropy

if TYPE_CHECKING:
    from draft.application.train_draft_agent.rl._run import TrainDraftAgentRLConfig


@dataclass
class _Batch:
    picks: PickBatch
    action_token: torch.Tensor    # (B,) absolute index of the taken PACK token, or -1
    learner_active: torch.Tensor  # (B,) bool
    critic_active: torch.Tensor   # (B,) bool
    reward_std: torch.Tensor      # (B,) standardized
    advantage: torch.Tensor       # (B,)


@dataclass(frozen=True)
class PolicyPair:
    """The model being trained and the frozen reference the KL penalty keeps it near."""

    model: DraftAgentModel
    reference: DraftAgentModel


@dataclass(frozen=True)
class LossSettings:
    """What weighs the RL loss's terms: the run's config (rollout temperature,
    value weight) and the entropy and KL coefficients at this point of the run."""

    config: TrainDraftAgentRLConfig
    entropy_coef: float
    kl_coef: float


def _collate(batch: list[RLExample], source: BatchSource) -> _Batch:
    device = source.device
    scale = source.critic_scale
    return _Batch(
        picks=PickBatch.padded([ex.state for ex in batch], source.table, device),
        action_token=torch.tensor([ex.state.action_position for ex in batch], device=device),
        learner_active=torch.tensor([ex.learner_active for ex in batch], device=device),
        critic_active=torch.tensor([ex.critic_active for ex in batch], device=device),
        reward_std=torch.tensor(
            [scale.standardize(ex.reward) for ex in batch], device=device, dtype=torch.float32,
        ),
        advantage=torch.tensor(
            [ex.advantage for ex in batch], device=device, dtype=torch.float32,
        ),
    )


@dataclass
class _LossOut:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    kl: torch.Tensor


def _compute_loss(models: PolicyPair, batch: _Batch, settings: LossSettings) -> _LossOut:
    """The RL loss (data-model §4). Distributions are π_T = softmax(logits / T)."""
    config = settings.config
    temp = float(config.rollout_temperature or 1.0)
    policy_logits, critic_pred = models.model(batch.picks)
    device = policy_logits.device
    scaled = policy_logits / temp

    policy = torch.zeros((), device=device)
    entropy = torch.zeros((), device=device)
    kl = torch.zeros((), device=device)
    learner = batch.learner_active
    if bool(learner.any()):
        logp = masked_log_softmax(scaled, batch.picks.pack_mask)  # (B, N)
        idx = batch.action_token.clamp(min=0).unsqueeze(1)
        logp_action = logp.gather(1, idx).squeeze(1)  # (B,)
        adv = batch.advantage[learner]
        policy = -(adv * logp_action[learner]).mean()
        entropy = policy_entropy(scaled, batch.picks.pack_mask)[learner].mean()
        with torch.no_grad():
            ref_logits, _ = models.reference(batch.picks)
        kl = kl_divergence(scaled, ref_logits / temp, batch.picks.pack_mask)[learner].mean()

    value = torch.zeros((), device=device)
    if bool(batch.critic_active.any()):
        active = batch.critic_active
        value = F.mse_loss(critic_pred[active], batch.reward_std[active])

    total = (
        policy + config.value_weight * value
        - settings.entropy_coef * entropy + settings.kl_coef * kl
    )
    return _LossOut(total, policy, value, entropy, kl)
