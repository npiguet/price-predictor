"""Unit tests for picker checkpoint save/load round-trip."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.infrastructure.picker_store import PickerSnapshot, PickerStore

EMB_DIM = 34


def _make_model() -> DeckPicker:
    return DeckPicker(DeckPickerConfig(embedding_dim=EMB_DIM, d_model=EMB_DIM, n_heads=2))


def _snapshot(
    model: DeckPicker, epoch: int = 1, reward: float = 0.0,
    training_config: dict[str, Any] | None = None,
) -> PickerSnapshot:
    """``model`` with a fresh AdamW optimizer, as a picker checkpoint saves it."""
    return PickerSnapshot(
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        epoch=epoch,
        best_validation_reward=reward,
        config=model.config,
        training_config=training_config or {},
    )


def _saved_then_edited(path: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """Save a fresh picker to ``path``, then rewrite its payload with ``edit``."""
    PickerStore().save_checkpoint(_snapshot(_make_model()), path)
    payload = torch.load(path, weights_only=False)
    edit(payload)
    torch.save(payload, path)
    return path


class TestCheckpointRoundTrip:
    def test_save_and_load_all_fields(self, tmp_path):
        model = _make_model()
        store = PickerStore()
        path = tmp_path / "test.pt"
        store.save_checkpoint(
            _snapshot(model, epoch=5, reward=4.2, training_config={"lr": 3e-4, "epochs": 5}),
            path,
        )

        loaded = store.load_checkpoint(path)
        assert loaded.epoch == 5
        assert loaded.best_validation_reward == pytest.approx(4.2)
        assert loaded.config == model.config
        assert loaded.model_state_dict
        assert loaded.optimizer_state_dict
        assert loaded.training_config == {"lr": 3e-4, "epochs": 5}

    def test_config_reconstructed_as_dataclass(self, tmp_path):
        store = PickerStore()
        path = tmp_path / "cfg.pt"
        store.save_checkpoint(_snapshot(_make_model()), path)
        loaded = store.load_checkpoint(path)
        assert isinstance(loaded.config, DeckPickerConfig)
        assert loaded.config.embedding_dim == EMB_DIM
        assert loaded.config.d_model == EMB_DIM

    def test_weights_survive_roundtrip(self, tmp_path):
        model = _make_model()
        store = PickerStore()
        path = tmp_path / "w.pt"
        store.save_checkpoint(_snapshot(model, reward=1.0), path)
        loaded = store.load_checkpoint(path)
        model2 = _make_model()
        model2.load_state_dict(loaded.model_state_dict)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            torch.testing.assert_close(p1, p2)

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
            PickerStore().load_checkpoint(path)

    def test_checkpoint_without_training_config_refused(self, tmp_path):
        path = _saved_then_edited(
            tmp_path / "no_training_config.pt",
            lambda payload: payload.pop("training_config"),
        )
        with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
            PickerStore().load_checkpoint(path)

    def test_checkpoint_with_old_aux_head_refused(self, tmp_path):
        def rename_to_aux_head(payload: dict[str, Any]) -> None:
            state = payload["model_state_dict"]
            for key in [k for k in state if k.startswith("pool_quality_head")]:
                state[key.replace("pool_quality_head", "aux_head")] = state.pop(key)

        path = _saved_then_edited(tmp_path / "old_aux.pt", rename_to_aux_head)
        with pytest.raises(MissingCheckpointEntry, match="pool_quality_head.weight"):
            PickerStore().load_checkpoint(path)


class TestFileNaming:
    def test_latest_and_best_share_schema(self, tmp_path):
        model = _make_model()
        store = PickerStore()

        latest = tmp_path / "latest.pt"
        best = tmp_path / "best_20260520.pt"
        store.save_checkpoint(
            _snapshot(model, epoch=1, reward=2.0, training_config={"lr": 3e-4}), latest,
        )
        store.save_checkpoint(
            _snapshot(model, epoch=2, reward=3.5, training_config={"lr": 3e-4}), best,
        )
        assert latest.exists()
        assert best.exists()
        loaded_latest = store.load_checkpoint(latest)
        loaded_best = store.load_checkpoint(best)
        assert loaded_latest.epoch == 1
        assert loaded_best.epoch == 2
        assert loaded_latest.best_validation_reward == pytest.approx(2.0)
        assert loaded_best.best_validation_reward == pytest.approx(3.5)


def test_load_model_is_the_saved_picker_in_eval_mode_on_the_device(tmp_path):
    model = _make_model()
    store = PickerStore()
    path = tmp_path / "picker.pt"
    store.save_checkpoint(_snapshot(model, epoch=0, reward=0.5), path)

    loaded = store.load_model(path, "cpu")

    assert isinstance(loaded, DeckPicker)
    assert not loaded.training
    assert loaded.config == model.config
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
