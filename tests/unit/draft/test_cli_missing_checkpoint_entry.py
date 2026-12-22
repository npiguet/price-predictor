"""A scorer checkpoint without ``best_scorer_accuracy`` makes the draft commands
exit 2 with the refusal message, not a traceback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from draft.infrastructure import cli
from tests.unit.sealed.checkpoint_files import scorer_payload_without_accuracy


def _scorer_without_best_scorer_accuracy(path: Path) -> Path:
    torch.save(scorer_payload_without_accuracy(), path)
    return path


def test_validate_builder_exits_2_naming_the_missing_entry(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    scorer = _scorer_without_best_scorer_accuracy(tmp_path / "scorer.pt")
    monkeypatch.setattr(sys, "argv", [
        "draft", "validate-builder", "--fresh-pools",
        "--scorer-checkpoint", str(scorer), "--picker-checkpoint", str(tmp_path / "p.pt"),
        "--cards-path", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2
    assert "'best_scorer_accuracy'" in capsys.readouterr().err
