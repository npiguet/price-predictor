"""A scorer or picker checkpoint without an entry its reader requires
(``best_scorer_accuracy``, ``training_config``) makes the sealed commands that
load it exit 2 with the refusal message, not a traceback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure import cli
from sealed.infrastructure.scorer_store import ScorerSnapshot, ScorerStore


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
    model = DeckScorer(ScorerConfig())
    ScorerStore().save_checkpoint(
        ScorerSnapshot(
            model,
            torch.optim.Adam(model.parameters()),
            epoch=7,
            best_scorer_accuracy=0.5,
            config=ScorerConfig(),
            training_config={},
        ),
        path,
    )
    payload = torch.load(path, weights_only=False)
    del payload["training_config"]
    torch.save(payload, path)
    return path


@pytest.mark.parametrize(("write_scorer", "entry"), [
    (_scorer_without_best_scorer_accuracy, "'best_scorer_accuracy'"),
    (_scorer_without_training_config, "'training_config'"),
])
def test_build_decks_exits_2_naming_the_missing_entry(
    tmp_path: Path, monkeypatch, capsys, write_scorer, entry,
) -> None:
    scorer = write_scorer(tmp_path / "scorer.pt")
    pools = tmp_path / "pools.txt"
    pools.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "sealed", "build-decks", "--pools-path", str(pools), "--label", "x",
        "--cards-path", str(tmp_path), "--checkpoint", str(scorer),
        "--output", str(tmp_path / "decks.txt"),
    ])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2
    assert entry in capsys.readouterr().err


def test_train_picker_resume_without_training_config_exits_2_naming_it(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
    from sealed.infrastructure.picker_store import PickerSnapshot, PickerStore

    config = DeckPickerConfig(embedding_dim=16, n_layers=1, n_heads=2, d_ff=32)
    picker = DeckPicker(config)
    resume = tmp_path / "latest.pt"
    PickerStore().save_checkpoint(
        PickerSnapshot(
            picker,
            torch.optim.Adam(picker.parameters()),
            epoch=1,
            best_validation_reward=0.0,
            config=config,
            training_config={},
        ),
        resume,
    )
    payload = torch.load(resume, weights_only=False)
    del payload["training_config"]
    torch.save(payload, resume)
    executed = []
    monkeypatch.setattr("sealed.application.train_picker.TrainPickerUseCase.execute",
                        lambda _self, config: executed.append(config))
    monkeypatch.setattr(sys, "argv", ["sealed", "train-picker", "--resume", str(resume)])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2
    assert executed == []
    assert "has no 'training_config' entry" in capsys.readouterr().err
