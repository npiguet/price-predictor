"""Gen-3 run control: the stall counter that annealing and stopping share.

Covers data-model §7 / spec FR-034, FR-035 and research D16. Patience and
annealing key off one counter — rounds since the last new best anchor margin —
so a decay resets it and an armed patience can only fire at the LR floor.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from draft.application.train_draft_agent._schedule import LearningRate
from draft.application.train_draft_agent.online._anchor_window import AnchorWindow
from draft.domain.draft_record import Booster, Drafter, DraftRecord

LEARNER = "gen-3"
ANCHOR = "gen-1"


def _draft(learner: float | None, anchor: float | None) -> DraftRecord:
    drafters = []
    for label, score in ((LEARNER, learner), (ANCHOR, anchor)):
        if score is not None:
            drafters.append(Drafter(label, ["x"] * 40, score))
    return DraftRecord("d", "r", "t", drafters, [Booster("TST", ["c0", "c1"])])


def _window(maxlen: int = 4) -> AnchorWindow:
    return AnchorWindow(maxlen, LEARNER, ANCHOR)


def _rate(decay_patience: int) -> LearningRate:
    """A rate of 1e-4 with two decays above its floor."""
    optimizer = torch.optim.AdamW(torch.nn.Linear(2, 2).parameters())
    config = SimpleNamespace(
        lr=1e-4, lr_decay_patience=decay_patience, lr_decay_factor=0.1, min_lr=1e-6)
    return LearningRate(optimizer, config, warmup_steps=1)


def _fill(window: AnchorWindow, n: int, learner: float = 1.0) -> None:
    """Populate the window to exactly full at a known margin."""
    for _ in range(n):
        window.add(_draft(learner, 0.0))


# --------------------------------------------------------------------------- #
# The stall counter (data-model § 7)
# --------------------------------------------------------------------------- #

def test_counter_stays_put_until_the_first_best_is_recorded() -> None:
    """Before the window fills there is no best, so nothing is being stalled on."""
    window = _window(maxlen=4)
    for round_index in range(3):
        window.add(_draft(1.0, 0.0))
        window.observe_round(round_index)
        assert window.rounds_since_best == 0
        assert window.best_margin is None


def test_counter_resets_on_a_new_best() -> None:
    window = _window(maxlen=2)
    _fill(window, 2, learner=1.0)
    assert window.observe_round(0) is True          # first best
    assert window.rounds_since_best == 0

    window.add(_draft(0.0, 0.0))                    # margin falls
    assert window.observe_round(1) is False
    assert window.rounds_since_best == 1

    window.add(_draft(5.0, 0.0))                    # new high margin
    assert window.observe_round(2) is True
    assert window.rounds_since_best == 0


def test_counter_increments_once_per_stalled_round() -> None:
    window = _window(maxlen=2)
    _fill(window, 2, learner=1.0)
    window.observe_round(0)

    for expected in (1, 2, 3):
        window.add(_draft(0.5, 0.0))                # never beats the first best
        window.observe_round(expected)
        assert window.rounds_since_best == expected


def test_a_decay_resets_the_counter() -> None:
    """The cooldown that lets annealing pre-empt stopping (FR-035)."""
    window = _window(maxlen=2)
    _fill(window, 2, learner=1.0)
    window.observe_round(0)
    for r in (1, 2):
        window.add(_draft(0.5, 0.0))
        window.observe_round(r)
    assert window.rounds_since_best == 2

    window.note_lr_decay()
    assert window.rounds_since_best == 0
    assert window.best_margin is not None  # the best itself is untouched


# --------------------------------------------------------------------------- #
# The interaction that makes annealing worth having (SC-010)
# --------------------------------------------------------------------------- #

def test_annealing_preempts_stopping_until_the_floor() -> None:
    """An armed patience must not fire while a further decay is possible."""
    window = _window(maxlen=1)
    window.add(_draft(1.0, 0.0))
    window.observe_round(0)

    rate = _rate(decay_patience=3)
    stopped_at = None

    for round_index in range(1, 40):
        window.add(_draft(0.5, 0.0))              # permanently stalled
        window.observe_round(round_index)
        if rate.after_eval(window.rounds_since_best) is not None:
            window.note_lr_decay()
            continue
        if window.rounds_since_best >= 6:
            stopped_at = round_index
            break

    assert stopped_at is not None
    # Two decays were available (1e-5, 1e-6); the stop waited for the floor.
    assert rate.decays_taken == 2
    assert rate.current == pytest.approx(1e-6)


def test_with_patience_disabled_the_run_anneals_and_continues() -> None:
    window = _window(maxlen=1)
    window.add(_draft(1.0, 0.0))
    window.observe_round(0)

    rate = _rate(decay_patience=3)
    for round_index in range(1, 30):
        window.add(_draft(0.5, 0.0))
        window.observe_round(round_index)
        if rate.after_eval(window.rounds_since_best) is not None:
            window.note_lr_decay()
        assert window.rounds_since_best < 30  # nothing ever stops it

    assert rate.current == pytest.approx(1e-6)
