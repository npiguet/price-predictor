"""Validation of the gen-1 agent over the validation set: the joint loss, top-k
imitation accuracy and per-pack critic MSE (FR-037).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from draft.application.train_draft_agent._examples import BatchSource
from draft.application.train_draft_agent.imitation._examples import DraftExample
from draft.application.train_draft_agent.imitation._loss import _collate, _compute_loss
from draft.domain.agent_model import DraftAgentModel
from draft.domain.pick_state import TYPE_PACK

if TYPE_CHECKING:
    from draft.application.train_draft_agent.imitation._run import TrainDraftAgentConfig


def imitation_topk_accuracy(
    predictions: list[tuple[np.ndarray, int]], k: int,
) -> float:
    """Top-k accuracy over (pack-action logits, target index) pairs (FR-037)."""
    if not predictions:
        return float("nan")
    hits = 0
    for logits, target in predictions:
        order = np.argsort(-logits)[:k]
        if target in order:
            hits += 1
    return hits / len(predictions)


def per_pack_critic_mse(
    preds: list[float], targets: list[float], pack_numbers: list[int],
) -> dict[int, float]:
    """MSE between standardized critic preds and targets, sliced by pack number."""
    by_pack: dict[int, list[tuple[float, float]]] = {}
    for p, t, pk in zip(preds, targets, pack_numbers):
        by_pack.setdefault(pk, []).append((p, t))
    out: dict[int, float] = {}
    for pk, pairs in by_pack.items():
        diffs = np.asarray([p - t for p, t in pairs], dtype=np.float64)
        out[pk] = float((diffs ** 2).mean())
    return out


@dataclass
class _ValidationReport:
    loss: float
    imitation: float
    critic: float
    top1: float
    top3: float
    per_pack_mse: dict[int, float]


def _validate(
    model: DraftAgentModel,
    validation_examples: list[DraftExample],
    source: BatchSource,
    config: TrainDraftAgentConfig,
) -> _ValidationReport:
    model.eval()
    if not validation_examples:
        return _ValidationReport(0.0, 0.0, 0.0, float("nan"), float("nan"), {})
    imitation_preds: list[tuple[np.ndarray, int]] = []
    critic_preds: list[float] = []
    critic_targets: list[float] = []
    critic_packs: list[int] = []
    total_imitation = 0.0
    total_critic = 0.0
    n_imitation = 0
    n_critic = 0
    with torch.no_grad():
        for start in range(0, len(validation_examples), config.batch_size):
            chunk = validation_examples[start:start + config.batch_size]
            batch = _collate(chunk, source)
            losses, logits, critic_pred = _compute_loss(
                model, batch, config.imitation_weight, config.critic_weight,
            )
            for i, ex in enumerate(chunk):
                if ex.imitation_active:
                    pack_idx = np.flatnonzero(ex.state.type_idx == TYPE_PACK)
                    row = logits[i, :ex.n_tokens].cpu().numpy()
                    pack_logits = row[pack_idx]
                    target_in_pack = int(np.flatnonzero(pack_idx == ex.state.action_position)[0])
                    imitation_preds.append((pack_logits, target_in_pack))
                if ex.critic_active:
                    critic_preds.append(float(critic_pred[i].cpu()))
                    critic_targets.append(source.critic_scale.standardize(ex.critic_target))
                    critic_packs.append(ex.state.pack_number)
            if bool(batch.imitation_active.any()):
                total_imitation += float(losses.imitation) * int(batch.imitation_active.sum())
                n_imitation += int(batch.imitation_active.sum())
            if bool(batch.critic_active.any()):
                total_critic += float(losses.critic) * int(batch.critic_active.sum())
                n_critic += int(batch.critic_active.sum())
    imitation = total_imitation / n_imitation if n_imitation else 0.0
    critic = total_critic / n_critic if n_critic else 0.0
    return _ValidationReport(
        loss=config.imitation_weight * imitation + config.critic_weight * critic,
        imitation=imitation,
        critic=critic,
        top1=imitation_topk_accuracy(imitation_preds, 1),
        top3=imitation_topk_accuracy(imitation_preds, 3),
        per_pack_mse=per_pack_critic_mse(critic_preds, critic_targets, critic_packs),
    )
