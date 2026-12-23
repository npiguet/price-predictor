"""The RL objective on the validation set, the best-checkpoint metric (research D9).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from draft.application.train_draft_agent.imitation._loss import BatchSource
from draft.application.train_draft_agent.rl._examples import RLExample
from draft.application.train_draft_agent.rl._loss import (
    LossSettings,
    PolicyPair,
    _collate,
    _compute_loss,
)


@dataclass
class _ValidationReport:
    loss: float
    policy: float
    value: float
    entropy: float
    kl: float


def _validate(
    models: PolicyPair,
    validation_examples: list[RLExample],
    source: BatchSource,
    settings: LossSettings,
) -> _ValidationReport:
    """The RL objective on the validation set (the best-checkpoint metric, research D9)."""
    if not validation_examples:
        return _ValidationReport(0.0, 0.0, 0.0, 0.0, 0.0)
    model = models.model
    batch_size = settings.config.batch_size
    model.eval()
    tot = pol = value_loss = ent = kl = 0.0
    n = 0
    with torch.no_grad():
        for s in range(0, len(validation_examples), batch_size):
            chunk = validation_examples[s:s + batch_size]
            batch = _collate(chunk, source)
            out = _compute_loss(models, batch, settings)
            bn = len(chunk)
            tot += float(out.total) * bn
            pol += float(out.policy) * bn
            value_loss += float(out.value) * bn
            ent += float(out.entropy) * bn
            kl += float(out.kl) * bn
            n += bn
    model.train()
    return _ValidationReport(tot / n, pol / n, value_loss / n, ent / n, kl / n)
