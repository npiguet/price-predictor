"""Unit tests for what ``train-scorer`` saves after an epoch: the rolling
``latest`` and the best checkpoint, and the best scorer accuracy each records."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from sealed.application.scorer_checkpoints import EpochAccuracy, _persist_checkpoint
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.checkpoints import ScorerStore


def _context(run_dir: Path) -> SimpleNamespace:
    """The parts of a training context a checkpoint is saved from."""
    model = DeckScorer(ScorerConfig())
    return SimpleNamespace(
        model=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        latest_path=run_dir / "latest.pt",
        best_path=run_dir / "best.pt",
        training_config={},
        encoder=None,
    )


def _recorded_best(path: Path) -> float:
    return ScorerStore().load_checkpoint(path).best_scorer_accuracy


class TestBestScorerAccuracyRecorded:
    def test_latest_of_a_peak_epoch_records_the_new_best(self, tmp_path):
        """A run resumed from the ``latest`` of its peak epoch must start from
        that peak: with the previous best it would take a worse later epoch
        for a new best and overwrite the best checkpoint with it."""
        ctx = _context(tmp_path)

        new_best, best = _persist_checkpoint(
            ctx, ScorerStore(), EpochAccuracy(epoch=3, scorer_accuracy=0.7, best_so_far=0.4),
        )

        assert (new_best, best) == (True, 0.7)
        assert _recorded_best(ctx.latest_path) == 0.7
        assert _recorded_best(ctx.best_path) == 0.7

    def test_an_epoch_below_the_best_keeps_it_and_writes_no_best(self, tmp_path):
        ctx = _context(tmp_path)

        new_best, best = _persist_checkpoint(
            ctx, ScorerStore(), EpochAccuracy(epoch=4, scorer_accuracy=0.3, best_so_far=0.7),
        )

        assert (new_best, best) == (False, 0.7)
        assert _recorded_best(ctx.latest_path) == 0.7
        assert not ctx.best_path.exists()
