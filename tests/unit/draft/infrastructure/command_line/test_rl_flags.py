"""train-draft-agent-rl CLI: startup validation, exit codes, resume precedence."""

from __future__ import annotations

import pytest

from draft.infrastructure.command_line import build_parser
from draft.infrastructure.command_line._train_draft_agent_rl import run_train_draft_agent_rl
from tests.unit.draft.infrastructure.command_line.trainer_configs import recorded, trainer_config

_REQUIRED = [
    "--checkpoint", "ref.pt", "--cards-path", "c", "--drafts-path", "d.jsonl",
    "--checkpoint-dir", "run",
]


def _args(argv: list[str]):
    return build_parser().parse_args(["train-draft-agent-rl", *argv])


def test_requires_exactly_one_of_checkpoint_or_resume() -> None:
    assert run_train_draft_agent_rl(_args([])) == 2  # neither
    assert run_train_draft_agent_rl(
        _args(["--checkpoint", "a.pt", "--resume", "b.pt"]),
    ) == 2  # both


def test_empty_learner_agents_rejected() -> None:
    args = _args([*_REQUIRED, "--rollout-temperature", "1.0"])
    assert run_train_draft_agent_rl(args) == 2


def test_missing_rollout_temperature_rejected() -> None:
    args = _args([*_REQUIRED, "--learner-agents", "gen-k"])
    assert run_train_draft_agent_rl(args) == 2


def test_nonpositive_rollout_temperature_rejected() -> None:
    args = _args([
        *_REQUIRED, "--learner-agents", "gen-k", "--rollout-temperature", "0",
    ])
    assert run_train_draft_agent_rl(args) == 2


def test_unknown_architecture_flag_is_a_parse_error() -> None:
    # The RL parser defines no architecture flags; passing one is a usage error.
    with pytest.raises(SystemExit):
        _args(["--checkpoint", "ref.pt", "--d-model", "256"])


def test_resume_precedence_cli_over_resumed_over_default(monkeypatch) -> None:
    # Resumed config supplies learner/temperature/lr; CLI overrides lr only.
    resumed = recorded(
        learner_agents=["gen-k"],
        rollout_temperature=1.5,
        lr=1e-4,           # overridden by CLI 2e-4
        gae_lambda=0.9,    # inherited
    )
    config = trainer_config(
        monkeypatch, ["train-draft-agent-rl", "--resume", "run.pt", "--lr", "2e-4"], resumed,
    )
    assert config.learner_agents == ("gen-k",)   # inherited (CLI absent)
    assert config.rollout_temperature == 1.5      # inherited
    assert config.lr == 2e-4                       # CLI override
    assert config.gae_lambda == 0.9               # inherited
    assert config.value_weight == 1.0             # dataclass default (neither set)


def test_cards_path_flag_is_accepted_and_resolved(monkeypatch) -> None:
    from pathlib import Path

    config = trainer_config(monkeypatch, [
        "train-draft-agent-rl", "--checkpoint", "ref.pt", "--learner-agents", "gen1",
        "--rollout-temperature", "1.0", "--drafts-path", "d.jsonl", "--checkpoint-dir", "run",
        "--cards-path", "output/cardsfolder-512",
    ])
    assert config.cards_path == Path("output/cardsfolder-512")
