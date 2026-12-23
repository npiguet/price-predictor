"""The LR-annealing flags of train-draft-agent: what is refused, and what a resumed
run continues from."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.application.train_draft_agent.imitation import TrainDraftAgentConfig
from draft.application.train_draft_agent.imitation._model_setup import CorpusShape, _resume_or_build
from draft.application.train_draft_agent.imitation._run import _validate_lr_decay
from draft.infrastructure.draft_agent_store import DraftAgentStore
from tests.unit.draft.agent_files import save_agent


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


def test_resume_inherits_decay_count_when_lr_unchanged(tmp_path: Path) -> None:
    path = save_agent(tmp_path, lr=3e-5, decay_count=2)
    cfg = _config(resume=path, lr=3e-5)  # same base LR
    resume, _ = _resume_or_build(
        cfg, DraftAgentStore(), CorpusShape(8, 3, 15, tmp_path / "cache"))
    assert resume.lr_decay_count == 2


def test_resume_resets_decay_count_on_explicit_lr_override(tmp_path: Path) -> None:
    path = save_agent(tmp_path, lr=3e-5, decay_count=2)
    cfg = _config(resume=path, lr=1e-6)  # different base LR
    resume, _ = _resume_or_build(
        cfg, DraftAgentStore(), CorpusShape(8, 3, 15, tmp_path / "cache"))
    assert resume.lr_decay_count == 0
