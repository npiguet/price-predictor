"""``train-encoder``'s learning rate: a linear warmup over the first 5% of the
steps, then constant (FR-022)."""

from __future__ import annotations

import pytest
import torch

from sealed.application.train_encoder._training_loop import _make_optimizer


def test_the_learning_rate_warms_up_then_stays():
    optimizer, scheduler = _make_optimizer(torch.nn.Linear(1, 1), lr=1e-3, total_steps=200)
    rates = []
    for _ in range(200):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:10] == pytest.approx([1e-4 * step for step in range(10)])
    assert rates[10:] == pytest.approx([1e-3] * 190)
