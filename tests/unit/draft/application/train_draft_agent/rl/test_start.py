"""Where train-draft-agent-rl starts from a checkpoint, and from a resumed run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from draft.application.train_draft_agent.rl import TrainDraftAgentRLConfig
from draft.application.train_draft_agent.rl._start import RLCorpus, start_models
from draft.domain.agent_model import CriticScale
from tests.unit.draft.agent_files import run_checkpoints, small_agent

_CORPUS = RLCorpus([], [], np.zeros((0, 8)), 8, 3, 15, Path("cache"))


def _start(**flags):
    config = TrainDraftAgentRLConfig(
        drafts_path=Path("d.jsonl"), cards_path=Path("cards"), checkpoint_dir=Path("run"), **flags)
    return start_models(config, _CORPUS, torch.device("cpu"))


@pytest.fixture
def files(tmp_path):
    return run_checkpoints(tmp_path, small_agent(), CriticScale(2.0, 3.0), lr=1e-4)


@pytest.mark.parametrize(("lr", "inherited"), [(1e-4, 2), (3e-5, 0)])
def test_a_resume_continues_annealing_unless_the_lr_is_overridden(files, lr, inherited):
    start = _start(resume=files.save_latest(4, 0.25, 2, {"generation": 3}), lr=lr)
    assert start.decays_taken == inherited
    assert (start.progress.start_epoch, start.progress.best_validation_loss) == (5, 0.25)
    assert start.optimizer_state is not None


def test_a_checkpoint_starts_a_fresh_run_from_its_weights(files):
    start = _start(checkpoint=files.save_latest(4, 0.25, 2, {"generation": 3}), lr=1e-4)
    assert (start.decays_taken, start.optimizer_state) == (0, None)
    assert (start.progress.start_epoch, start.progress.best_validation_loss) == (0, float("inf"))
    assert start.critic_scale == CriticScale(2.0, 3.0)


@pytest.mark.parametrize(("flag", "metadata", "generation"), [
    ("checkpoint", None, 2), ("checkpoint", {"generation": 3}, 4),
    ("resume", {"generation": 3}, 3), ("resume", None, 2),
])
def test_a_checkpoint_is_the_generation_before_and_a_resume_the_same(
    files, flag, metadata, generation,
):
    assert _start(**{flag: files.save_latest(0, 0.5, 0, metadata)}).generation == generation


def test_the_kl_reference_is_another_model_with_the_weights_the_run_starts_from(files):
    models = _start(checkpoint=files.save_latest(0, 0.5, 0)).models
    assert models.reference is not models.model
    assert not models.reference.training
    assert not any(p.requires_grad for p in models.reference.parameters())
    assert all(p.requires_grad for p in models.model.parameters())
    for ours, theirs in zip(models.model.parameters(), models.reference.parameters(), strict=True):
        assert torch.equal(ours, theirs)
