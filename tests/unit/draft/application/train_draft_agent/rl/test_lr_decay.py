"""Where train-draft-agent-rl continues annealing on ``--resume``."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.application.train_draft_agent.rl import TrainDraftAgentRLConfig
from draft.application.train_draft_agent.rl._model_setup import _resume_or_build
from draft.infrastructure.draft_agent_store import DraftAgentStore
from tests.unit.draft.agent_files import save_agent


@pytest.mark.parametrize(("lr", "inherited"), [(1e-4, 2), (3e-5, 0)])
def test_an_rl_resume_restarts_annealing_only_under_another_lr(
    tmp_path: Path, lr: float, inherited: int,
) -> None:
    path = save_agent(tmp_path, lr=1e-4, decay_count=2)
    config = TrainDraftAgentRLConfig(
        drafts_path=Path("d.jsonl"), cards_path=Path("cards"), checkpoint_dir=Path("run"),
        resume=path, lr=lr,
    )
    resume = _resume_or_build(config, DraftAgentStore(), 8, tmp_path / "cache")
    assert resume.lr_decay_count == inherited
