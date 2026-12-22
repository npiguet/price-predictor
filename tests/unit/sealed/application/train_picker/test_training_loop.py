"""Unit tests for the picker training loop's entropy schedule and early stop."""

from __future__ import annotations

import pytest

from sealed.application.train_picker._training_loop import _EntropySchedule, _should_stop


class TestEntropySchedule:
    def test_held_constant_then_decays_on_plateau(self):
        sched = _EntropySchedule(initial=0.01, decay_after=3, factor=0.9)
        # 4 monotonically improving epochs: coef unchanged (arming happens but
        # each epoch also sets a new best, so no decay yet).
        for r in [1.0, 2.0, 3.0, 4.0]:
            coef = sched.update(r)
            assert coef == pytest.approx(0.01)
        # Now a plateau (no new best) after arming -> decay.
        coef = sched.update(3.5)
        assert coef == pytest.approx(0.009)
        coef = sched.update(3.4)
        assert coef == pytest.approx(0.0081)

    def test_no_decay_before_arming(self):
        sched = _EntropySchedule(initial=0.05, decay_after=5, factor=0.9)
        # Plateau immediately, never armed -> no decay.
        for r in [1.0, 0.5, 0.4]:
            coef = sched.update(r)
        assert coef == pytest.approx(0.05)


class TestEarlyStop:
    def test_fires_at_patience(self):
        assert not _should_stop(2, 3)
        assert _should_stop(3, 3)
        assert _should_stop(5, 3)
