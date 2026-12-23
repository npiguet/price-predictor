"""A device-resident batch of gen-1 examples and its joint loss:
``imitation_weight·CE + critic_weight·MSE`` (FR-032, FR-033).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from draft.application.train_draft_agent._examples import BatchSource
from draft.application.train_draft_agent.imitation._examples import DraftExample
from draft.domain.agent_model import DraftAgentModel, PickBatch
from run_files.torch_training import masked_log_softmax


@dataclass
class _Batch:
    picks: PickBatch
    target_token: torch.Tensor      # (B,) absolute index, -1 if inactive
    imitation_active: torch.Tensor  # (B,) bool
    critic_active: torch.Tensor     # (B,) bool
    critic_target: torch.Tensor     # (B,) standardized


def _collate(batch: list[DraftExample], source: BatchSource) -> _Batch:
    device = source.device
    scale = source.critic_scale
    return _Batch(
        picks=PickBatch.padded([ex.state for ex in batch], source.table, device),
        target_token=torch.tensor([ex.state.action_position for ex in batch], device=device),
        imitation_active=torch.tensor([ex.imitation_active for ex in batch], device=device),
        critic_active=torch.tensor([ex.critic_active for ex in batch], device=device),
        critic_target=torch.tensor(
            [scale.standardize(ex.critic_target) for ex in batch],
            device=device, dtype=torch.float32,
        ),
    )


@dataclass
class _LossOut:
    total: torch.Tensor
    imitation: torch.Tensor
    critic: torch.Tensor


def _compute_loss(
    model: DraftAgentModel, batch: _Batch, imitation_weight: float, critic_weight: float,
) -> tuple[_LossOut, torch.Tensor, torch.Tensor]:
    """Return (losses, policy_logits, critic_pred)."""
    policy_logits, critic_pred = model(batch.picks)
    device = policy_logits.device

    imitation = torch.zeros((), device=device)
    if bool(batch.imitation_active.any()):
        logp = masked_log_softmax(policy_logits, batch.picks.pack_mask)  # (B, N)
        idx = batch.target_token.clamp(min=0).unsqueeze(1)
        nll = -logp.gather(1, idx).squeeze(1)  # (B,)
        active = batch.imitation_active
        imitation = nll[active].mean()

    critic = torch.zeros((), device=device)
    if bool(batch.critic_active.any()):
        active = batch.critic_active
        critic = F.mse_loss(critic_pred[active], batch.critic_target[active])

    total = imitation_weight * imitation + critic_weight * critic
    return _LossOut(total, imitation, critic), policy_logits, critic_pred
