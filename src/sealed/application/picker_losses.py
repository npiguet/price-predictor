"""The ``train-picker`` loss: the picker-loss term of either objective, the entropy
bonus and the auxiliary term that predicts a pool's mean picker reward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

_ADVANTAGE_STD_EPS = 1e-6  # floor for the per-pool std in GRPO advantage norm.


@dataclass
class _Losses:
    picker_loss: torch.Tensor
    entropy_loss: torch.Tensor
    aux_loss: torch.Tensor
    total: torch.Tensor
    baseline: torch.Tensor   # (B,)
    advantage: torch.Tensor  # (B, S), detached


@dataclass(frozen=True)
class LossInputs:
    """One batch's loss inputs: the sampled decks' ``(B, S)`` picker rewards and
    log-probabilities, and the deck picker's ``(B,)`` entropy and aux prediction."""

    picker_rewards: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    aux_pred: torch.Tensor


@dataclass(frozen=True)
class LossSpec:
    """How the loss weighs its terms: the entropy and aux weights, and the
    picker objective with its advantage normalization and ``topk``."""

    entropy_coef: float
    aux_weight: float
    normalize_advantage: bool = False
    objective: str = "reinforce"
    topk: int = 16


def _compute_losses(inputs: LossInputs, spec: LossSpec) -> _Losses:
    """Assemble the picker training loss (spec § 3.3, § 3.4, FR-039).

    ``picker_rewards`` and ``log_prob`` are ``(B, S)``; ``entropy`` and ``aux_pred``
    are ``(B,)``. The per-pool baseline is the mean picker reward; the aux target is
    the detached per-pool mean picker reward (FR-015). The entropy and aux terms are
    identical across objectives; only the picker-loss term differs.

    ``objective="reinforce"`` (default): advantage-weighted gradient of the picker loss
    with a detached per-pool baseline (FR-014). When ``normalize_advantage``
    is set, the centered picker reward is divided by the per-pool picker-reward std
    (GRPO-style group normalization) — within-pool picker-reward variance is small
    (the sampled decks share most cards), so raw advantages are tiny and the
    gradient weak; rescaling to unit variance gives a consistent step. A
    degenerate pool (all samples equal) keeps a ~0 advantage.

    ``objective="topk"`` (FR-039): picker-reward-ranked. Per pool, keep
    the ``topk`` highest-picker-reward sampled decks and maximize their log-prob by
    plain max-likelihood (no baseline/advantage term). Depends only on the
    ranking, not the (tiny) advantage magnitudes, and has no high-variance
    negative-gradient term.
    """
    picker_rewards, log_prob = inputs.picker_rewards, inputs.log_prob
    entropy, aux_pred = inputs.entropy, inputs.aux_pred
    entropy_coef, aux_weight, topk = spec.entropy_coef, spec.aux_weight, spec.topk
    normalize_advantage, objective = spec.normalize_advantage, spec.objective
    baseline = picker_rewards.mean(dim=1)
    centered = picker_rewards - baseline.unsqueeze(1)
    if normalize_advantage:
        std = picker_rewards.std(dim=1, unbiased=False, keepdim=True)
        centered = centered / (std + _ADVANTAGE_STD_EPS)
    advantage = centered.detach()
    if objective == "topk":
        k = min(topk, picker_rewards.shape[1])
        topk_idx = picker_rewards.topk(k, dim=1).indices  # (B, k)
        selected_log_prob = log_prob.gather(1, topk_idx)
        picker_loss = -selected_log_prob.mean()
    else:
        picker_loss = -(advantage * log_prob).mean()
    entropy_loss = -entropy_coef * entropy.mean()
    aux_loss = F.mse_loss(aux_pred, baseline.detach())
    total = picker_loss + entropy_loss + aux_weight * aux_loss
    return _Losses(picker_loss, entropy_loss, aux_loss, total, baseline, advantage)
