"""A scorer or picker checkpoint without an entry its reader requires
(``best_scorer_accuracy``, ``training_config``) makes the sealed commands that
load it exit 2 with the refusal message, not a traceback."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.command_line import main
from tests.unit.sealed.checkpoint_files import (
    edit_checkpoint,
    save_picker_checkpoint,
    save_scorer_checkpoint,
)


def _scorer_without_best_scorer_accuracy(path: Path) -> Path:
    torch.save(
        {"model_state_dict": DeckScorer(ScorerConfig()).state_dict(),
         "optimizer_state_dict": {}, "epoch": 7,
         "config": {"d_model": 544, "n_layers": 2, "n_heads": 4,
                    "n_seeds": 4, "d_ff": 1088, "mlp_hidden": 256}},
        path,
    )
    return path


def _scorer_without_training_config(path: Path) -> Path:
    save_scorer_checkpoint(path, DeckScorer(ScorerConfig()), epoch=7)
    return edit_checkpoint(path, lambda payload: payload.pop("training_config"))


@pytest.fixture
def run_cli(monkeypatch, capsys):
    """Run ``python -m sealed`` with the given arguments; return its exit code
    and what it wrote to stderr."""
    def run(*argv: str) -> tuple[int, str]:
        with pytest.raises(SystemExit) as exit_:
            main(argv)
        return exit_.value.code, capsys.readouterr().err

    return run


@pytest.mark.parametrize(("write_scorer", "entry"), [
    (_scorer_without_best_scorer_accuracy, "'best_scorer_accuracy'"),
    (_scorer_without_training_config, "'training_config'"),
])
def test_build_decks_exits_2_naming_the_missing_entry(
    tmp_path: Path, run_cli, write_scorer, entry,
) -> None:
    scorer = write_scorer(tmp_path / "scorer.pt")
    pools = tmp_path / "pools.txt"
    pools.write_text("", encoding="utf-8")
    code, err = run_cli(
        "build-decks", "--pools-path", str(pools), "--label", "x",
        "--cards-path", str(tmp_path), "--checkpoint", str(scorer),
        "--output", str(tmp_path / "decks.txt"),
    )
    assert code == 2
    assert entry in err


def test_train_picker_resume_without_training_config_exits_2_naming_it(
    tmp_path: Path, monkeypatch, run_cli,
) -> None:
    from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig

    config = DeckPickerConfig(embedding_dim=16, n_layers=1, n_heads=2, d_ff=32)
    resume = tmp_path / "latest.pt"
    save_picker_checkpoint(resume, DeckPicker(config), epoch=1)
    edit_checkpoint(resume, lambda payload: payload.pop("training_config"))
    executed = []
    monkeypatch.setattr("sealed.application.train_picker.TrainPickerUseCase.execute",
                        lambda _self, config: executed.append(config))
    code, err = run_cli("train-picker", "--resume", str(resume))
    assert code == 2
    assert executed == []
    assert "has no 'training_config' entry" in err
