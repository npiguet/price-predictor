"""The learning rate over a run: the warmup, the plateau decays, the floor, the resume."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from draft.application.train_draft_agent._schedule import LearningRate


def _optimizer(lr: float = 1e-3) -> torch.optim.Optimizer:
    layer = torch.nn.Linear(2, 2)
    for parameter in layer.parameters():
        parameter.grad = torch.zeros_like(parameter)
    return torch.optim.AdamW([{"params": list(layer.parameters()), "lr": lr}])


def _config(lr: float = 1e-3, patience: int | None = 3, min_lr: float | None = None):
    return SimpleNamespace(lr=lr, lr_decay_patience=patience, lr_decay_factor=0.1, min_lr=min_lr)


def _rate(decays_taken: int = 0, **config) -> LearningRate:
    return LearningRate(_optimizer(), _config(**config), warmup_steps=1, decays_taken=decays_taken)


def _rates_over(optimizer: torch.optim.Optimizer, rate: LearningRate, steps: int) -> list[float]:
    """The optimizer's rate after each of ``steps`` steps."""
    rates = []
    for _ in range(steps):
        optimizer.step()
        rate.step()
        rates.append(optimizer.param_groups[0]["lr"])
    return rates


def test_the_rate_ramps_up_linearly_and_then_stays():
    optimizer = _optimizer()
    rate = LearningRate(optimizer, _config(), warmup_steps=4)
    assert optimizer.param_groups[0]["lr"] == 0.0
    assert _rates_over(optimizer, rate, 6) == pytest.approx(
        [0.25e-3, 0.5e-3, 0.75e-3, 1e-3, 1e-3, 1e-3])


@pytest.mark.parametrize(("warmup_steps", "whole"), [(0.0, 1), (0.5, 1), (2.1, 3)])
def test_a_fraction_of_a_warmup_step_is_rounded_up(warmup_steps, whole):
    optimizer = _optimizer()
    rate = LearningRate(optimizer, _config(), warmup_steps=warmup_steps)
    assert _rates_over(optimizer, rate, whole).index(pytest.approx(1e-3)) == whole - 1


def test_a_decay_takes_effect_on_the_next_step_without_a_second_warmup():
    optimizer = _optimizer()
    rate = LearningRate(optimizer, _config(), warmup_steps=4)
    _rates_over(optimizer, rate, 4)
    assert rate.after_eval(3) == pytest.approx(1e-4)
    assert _rates_over(optimizer, rate, 2) == pytest.approx([1e-4, 1e-4])


def test_it_decays_at_the_patience_and_not_before():
    rate = _rate()
    assert rate.after_eval(2) is None
    assert (rate.decays_taken, rate.current) == (0, pytest.approx(1e-3))
    assert rate.after_eval(3) == pytest.approx(1e-4)
    assert rate.decays_taken == 1


def test_without_a_patience_it_never_decays():
    rate = _rate(patience=None)
    assert rate.after_eval(999) is None
    assert rate.decays_taken == 0


@pytest.mark.parametrize(("min_lr", "decays"), [(None, 3), (1e-5, 2)])
def test_no_decay_goes_below_the_floor(min_lr, decays):
    """The default floor is a thousandth of the rate; reaching it exactly is allowed."""
    rate = _rate(min_lr=min_lr)
    taken = [rate.after_eval(3) for _ in range(decays + 2)]
    assert taken[:decays] == pytest.approx([10.0 ** -(4 + i) for i in range(decays)])
    assert taken[decays:] == [None, None]
    assert rate.decays_taken == decays


def test_a_resumed_run_continues_from_the_decays_taken():
    optimizer = _optimizer()
    rate = LearningRate(optimizer, _config(), warmup_steps=1, decays_taken=2)
    assert rate.current == pytest.approx(1e-5)
    assert _rates_over(optimizer, rate, 1) == pytest.approx([1e-5])


def test_the_configured_rate_replaces_a_restored_optimizers():
    """A saved optimizer holds the ``initial_lr`` its own scheduler gave it, which a new
    scheduler would take for its base: a resumed ``--lr`` would then be lost."""
    old = _optimizer(3e-4)
    LearningRate(old, _config(lr=3e-4), warmup_steps=2)
    saved = old.state_dict()
    assert saved["param_groups"][0]["initial_lr"] == 3e-4

    resumed = _optimizer(3e-6)
    resumed.load_state_dict(saved)
    rate = LearningRate(resumed, _config(lr=3e-6), warmup_steps=2)
    assert _rates_over(resumed, rate, 3) == pytest.approx([1.5e-6, 3e-6, 3e-6])


def _evals_until_stop(decay_patience: int | None, stop_patience: int) -> tuple[list[int], int]:
    """The evals that decay, and the one that stops a run that never improves, when a
    decay restarts the count as every trainer's loop does."""
    rate = _rate(patience=decay_patience)
    since_best = eval_index = 0
    decays: list[int] = []
    while since_best < stop_patience:
        eval_index += 1
        since_best += 1
        if rate.after_eval(since_best) is not None:
            decays.append(eval_index)
            since_best = 0
    return decays, eval_index


def test_a_run_stops_only_once_it_can_no_longer_decay():
    assert _evals_until_stop(decay_patience=3, stop_patience=30) == ([3, 6, 9], 39)
    assert _evals_until_stop(decay_patience=None, stop_patience=30) == ([], 30)
