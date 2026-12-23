"""The config an offline draft trainer hands its use case, for a command line
and, on ``--resume``, for what the resumed checkpoint recorded."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from draft.infrastructure.cli import build_parser

#: The paths a fresh offline trainer must be given.
FRESH_PATHS = ["--drafts-path", "d.jsonl", "--cards-path", "cards", "--checkpoint-dir", "run"]

_USE_CASES = {
    "train-draft-agent": "draft.application.train_draft_agent.imitation.TrainDraftAgentUseCase",
    "train-draft-agent-rl": "draft.application.train_draft_agent.rl.TrainDraftAgentRLUseCase",
}


def recorded(**entries: Any) -> dict[str, Any]:
    """A resumed run's ``training_config``: what every offline trainer must
    find recorded, with ``entries`` on top."""
    return {
        "drafts_path": "rec/drafts.jsonl", "cards_path": "rec/cards",
        "checkpoint_dir": "rec/run", "card_embeddings_path": None,
        "validation_fraction": 0.0025, **entries,
    }


def trainer_config(monkeypatch, argv: list[str], training_config: dict[str, Any] | None = None):
    """The config the trainer command ``argv`` hands its use case; a
    ``--resume`` in ``argv`` resumes a checkpoint that recorded
    ``training_config``."""
    handed: list[Any] = []
    monkeypatch.setattr(
        "draft.infrastructure.draft_agent_store.DraftAgentStore.load_checkpoint",
        lambda _self, _path: SimpleNamespace(training_config=training_config),
    )
    monkeypatch.setattr(
        f"{_USE_CASES[argv[0]]}.execute", lambda _self, config: handed.append(config),
    )
    args = build_parser().parse_args(argv)
    assert args.func(args) == 0
    return handed[0]
