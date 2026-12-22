"""Unit tests for the picker's checkpoints: what a run's files hold, and the
picker and run state a saved one reads back as."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.checkpoints import (
    PickerRunFiles,
    PickerSnapshot,
    load_picker,
    load_training_checkpoint,
)
from tests.unit.sealed.checkpoint_files import (
    edit_checkpoint,
    save_picker_checkpoint,
    save_scorer_checkpoint,
)

EMB_DIM = 34


def _make_model() -> DeckPicker:
    return DeckPicker(DeckPickerConfig(embedding_dim=EMB_DIM, d_model=EMB_DIM, n_heads=2))


def _snapshot(model: DeckPicker, epoch: int = 1, reward: float = 0.0) -> PickerSnapshot:
    """``model`` with a fresh AdamW optimizer, as a picker checkpoint saves it."""
    return PickerSnapshot(model, torch.optim.AdamW(model.parameters(), lr=1e-3), epoch, reward)


class TestCheckpointRoundTrip:
    def test_a_checkpoint_reads_back_its_run_and_picker(self, tmp_path):
        model = _make_model()
        path = tmp_path / "test.pt"
        save_picker_checkpoint(
            path, model, epoch=5, best_validation_reward=4.2,
            training_config={"lr": 3e-4, "epochs": 5},
        )

        loaded = load_training_checkpoint(path, DeckPicker)

        assert loaded.next_epoch == 6
        assert loaded.best == pytest.approx(4.2)
        assert loaded.training_config == {"lr": 3e-4, "epochs": 5}
        assert isinstance(loaded.model.config, DeckPickerConfig)
        assert loaded.model.config == model.config
        for p1, p2 in zip(model.parameters(), loaded.model.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_the_payload_holds_the_picker_and_its_run_only(self, tmp_path):
        path = tmp_path / "keys.pt"
        save_picker_checkpoint(path, _make_model())

        assert list(torch.load(path, weights_only=False)) == [
            "model_state_dict", "optimizer_state_dict", "epoch", "best_validation_reward",
            "training_config", "config",
        ]

    def test_restore_puts_the_saved_state_into_a_new_optimizer(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sum(parameter.sum() for parameter in model.parameters()).backward()
        optimizer.step()
        PickerRunFiles(tmp_path, {}).save(PickerSnapshot(model, optimizer, 0, 0.0), new_best=False)

        loaded = load_training_checkpoint(tmp_path / "latest.pt", DeckPicker)
        restored = torch.optim.AdamW(loaded.model.parameters(), lr=1e-3)
        loaded.restore(restored, torch.device("cpu"))

        saved_steps = [slot["step"] for slot in optimizer.state.values()]
        assert saved_steps
        assert [slot["step"] for slot in restored.state.values()] == saved_steps

    def test_checkpoint_without_best_validation_reward_refused(self, tmp_path):
        path = tmp_path / "no_metric.pt"
        torch.save(
            {
                "model_state_dict": _make_model().state_dict(),
                "optimizer_state_dict": {},
                "epoch": 3,
                "config": {"embedding_dim": EMB_DIM, "d_model": EMB_DIM,
                           "n_layers": 4, "n_heads": 2, "d_ff": 136,
                           "dropout": 0.0},
            },
            path,
        )
        with pytest.raises(MissingCheckpointEntry, match="'best_validation_reward'"):
            load_training_checkpoint(path, DeckPicker)

    def test_checkpoint_without_training_config_refused(self, tmp_path):
        path = tmp_path / "no_training_config.pt"
        save_picker_checkpoint(path, _make_model())
        edit_checkpoint(path, lambda payload: payload.pop("training_config"))

        with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
            load_training_checkpoint(path, DeckPicker)

    def test_a_scorer_checkpoint_is_refused_as_a_picker_checkpoint(self, tmp_path):
        path = tmp_path / "scorer.pt"
        save_scorer_checkpoint(path, DeckScorer(ScorerConfig()))

        with pytest.raises(MissingCheckpointEntry, match="is not a deck picker checkpoint"):
            load_training_checkpoint(path, DeckPicker)

    def test_checkpoint_with_old_aux_head_refused(self, tmp_path):
        def rename_to_aux_head(payload: dict[str, Any]) -> None:
            state = payload["model_state_dict"]
            for key in [k for k in state if k.startswith("pool_quality_head")]:
                state[key.replace("pool_quality_head", "aux_head")] = state.pop(key)

        path = tmp_path / "old_aux.pt"
        save_picker_checkpoint(path, _make_model())
        edit_checkpoint(path, rename_to_aux_head)

        with pytest.raises(MissingCheckpointEntry, match="pool_quality_head.weight"):
            load_training_checkpoint(path, DeckPicker)


class TestRunFiles:
    def test_a_run_keeps_latest_and_its_own_timestamped_best(self, tmp_path):
        files = PickerRunFiles(tmp_path / "run", {"lr": 3e-4})

        assert (tmp_path / "run").is_dir()
        assert files.best_path.parent == tmp_path / "run"
        assert files.best_path.name.startswith("best_")
        assert files.best_path.suffix == ".pt"

    def test_a_validation_that_is_no_new_best_writes_latest_only(self, tmp_path):
        files = PickerRunFiles(tmp_path, {"lr": 3e-4})

        files.save(_snapshot(_make_model(), epoch=1, reward=2.0), new_best=False)

        loaded = load_training_checkpoint(tmp_path / "latest.pt", DeckPicker)
        assert (loaded.next_epoch, loaded.best) == (2, 2.0)
        assert not files.best_path.exists()

    def test_a_new_best_writes_the_same_payload_to_latest_and_best(self, tmp_path):
        files = PickerRunFiles(tmp_path, {"lr": 3e-4})

        files.save(_snapshot(_make_model(), epoch=2, reward=3.5), new_best=True)

        for path in (tmp_path / "latest.pt", files.best_path):
            loaded = load_training_checkpoint(path, DeckPicker)
            assert (loaded.next_epoch, loaded.best) == (3, 3.5)
            assert loaded.training_config == {"lr": 3e-4}


def test_load_picker_is_the_saved_picker_in_eval_mode_on_the_device(tmp_path):
    model = _make_model()
    path = tmp_path / "picker.pt"
    save_picker_checkpoint(path, model, best_validation_reward=0.5)

    loaded = load_picker(path, "cpu")

    assert isinstance(loaded, DeckPicker)
    assert not loaded.training
    assert loaded.config == model.config
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
