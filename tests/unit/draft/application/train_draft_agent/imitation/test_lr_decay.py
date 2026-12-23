"""The LR-annealing flags of train-draft-agent: what is refused, and what a resumed
run continues from."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from draft.application.train_draft_agent.imitation import TrainDraftAgentConfig
from draft.application.train_draft_agent.imitation._run import _validate_lr_decay
from draft.application.train_draft_agent.imitation._start import (
    CorpusShape,
    PreparedCorpus,
    start_model,
)
from draft.domain.agent_model import CriticScale
from tests.unit.draft.agent_files import run_checkpoints, small_agent


def _config(**kwargs) -> TrainDraftAgentConfig:
    return TrainDraftAgentConfig(
        drafts_path=Path("d.jsonl"), cards_path=Path("cards"), checkpoint_dir=Path("run"),
        **kwargs,
    )

def test_validate_lr_decay_accepts_disabled_and_valid() -> None:
    _validate_lr_decay(_config())  # disabled: no-op
    _validate_lr_decay(
        _config(lr_decay_patience=10, patience=30, lr_decay_factor=0.1)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr_decay_patience": 0},                       # must be >= 1
        {"lr_decay_patience": 10, "lr_decay_factor": 1.0},   # factor in (0,1)
        {"lr_decay_patience": 10, "lr_decay_factor": 0.0},
        {"lr_decay_patience": 30, "patience": 30},      # must be < patience
        {"lr_decay_patience": 40, "patience": 30},
    ],
)
def test_validate_lr_decay_rejects_bad_combos(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        _validate_lr_decay(_config(**kwargs))


@pytest.mark.parametrize(("lr", "decays"), [(3e-5, 2), (1e-6, 0)])
def test_a_resume_continues_annealing_unless_the_lr_is_overridden(tmp_path, lr, decays):
    saved = run_checkpoints(tmp_path, small_agent(), lr=3e-5).save_latest(2, 0.5, 2)
    corpus = PreparedCorpus(
        [], [], np.zeros((0, 8)), CorpusShape(8, 3, 15, tmp_path / "cache"), CriticScale(9.0, 9.0))

    start = start_model(_config(resume=saved, lr=lr), corpus)

    assert start.decays_taken == decays
    assert (start.progress.start_epoch, start.progress.best_validation_loss) == (3, 0.5)
    assert start.optimizer_state is not None
    assert start.critic_scale == CriticScale(0.0, 1.0), "the checkpoint's, not the corpus's"
