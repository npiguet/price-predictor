"""The checkpoints an online run leaves after its rounds."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.application.train_draft_agent.online import TrainDraftAgentOnlineConfig
from draft.application.train_draft_agent.online._checkpoints import OnlineCheckpoints
from draft.domain.agent_model import CriticScale
from tests.unit.draft.agent_files import run_checkpoints, small_agent, stored


@pytest.fixture
def checkpoints(tmp_path) -> OnlineCheckpoints:
    """Those of a run from a generation-1 learner, a snapshot every two rounds."""
    config = TrainDraftAgentOnlineConfig(
        learner_label="gen-3", learner_checkpoint=Path("gen1.pt"), scorer_checkpoint=Path("s.pt"),
        agent_temperatures={"gen-3": 2.0, "gen-1": 0.5}, drafts_per_round=4, snapshot_every=2,
        lr=1e-3, cards_path=Path("cards"), output_path=Path("d.jsonl"),
        checkpoint_dir=tmp_path / "run", worker_log_dir=tmp_path / "run" / "logs",
    )
    files = run_checkpoints(config.checkpoint_dir, small_agent(), CriticScale(2.5, 1.5))
    return OnlineCheckpoints(files, config, generation=1)


def test_a_round_without_a_new_best_rewrites_latest_only(checkpoints, tmp_path):
    checkpoints.after_round(1, 0, new_best_margin=None)
    assert [path.name for path in (tmp_path / "run").iterdir()] == ["latest.pt"]
    assert (checkpoints.best_path, checkpoints.snapshot_path) == (None, None)


def test_a_new_best_and_a_due_snapshot_are_files_of_their_own(checkpoints, tmp_path, capsys):
    checkpoints.after_round(2, 0, new_best_margin=0.125)
    assert checkpoints.best_path.parent == checkpoints.snapshot_path.parent == tmp_path / "run"
    assert checkpoints.best_path.name.startswith("best_")
    assert checkpoints.best_path.exists() and checkpoints.snapshot_path.exists()
    lines = [line.split("] ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    assert lines == [
        f"saved {tmp_path / 'run' / 'latest.pt'} (round 1)",
        f"best {checkpoints.best_path} (round 1, margin +0.125)",
        f"snapshot {checkpoints.snapshot_path} (round 2)",
    ]


def test_a_checkpoint_records_the_run_it_came_from(checkpoints):
    """The learner's own temperature and the whole field's: margins are only comparable
    within one field. The critic is carried through, and there is no validation loss."""
    checkpoints.after_round(1, 3, new_best_margin=None)
    payload = stored(checkpoints.latest_path)
    assert payload["rl_metadata"] == {
        "generation": 2, "base_checkpoint": "gen1.pt", "algorithm": "online-grpo", "lr": 1e-3,
        "rollout_temperature": 2.0, "agent_temperatures": {"gen-3": 2.0, "gen-1": 0.5},
        "drafts_per_round": 4, "lr_decay_count": 3,
    }
    assert (payload["epoch"], payload["best_validation_loss"]) == (1, float("inf"))
    assert (payload["critic_mean"], payload["critic_std"]) == (2.5, 1.5)
    assert payload["lr_decay_count"] == 3
