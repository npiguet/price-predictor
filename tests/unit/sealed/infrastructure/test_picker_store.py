"""Unit tests for picker checkpoint save/load round-trip."""

from __future__ import annotations

import pytest
import torch

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.infrastructure.picker_store import PickerSnapshot, PickerStore

EMB_DIM = 34


def _make_model() -> DeckPicker:
    return DeckPicker(DeckPickerConfig(embedding_dim=EMB_DIM, d_model=EMB_DIM, n_heads=2))


class TestCheckpointRoundTrip:
    def test_save_and_load_all_fields(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        config = model.config

        store = PickerStore()
        path = tmp_path / "test.pt"
        store.save_checkpoint(
            PickerSnapshot(
                model,
                optimizer,
                epoch=5,
                best_validation_reward=4.2,
                config=config,
                training_config={"lr": 3e-4, "epochs": 5},
            ),
            path,
        )

        loaded = store.load_checkpoint(path)
        assert loaded.epoch == 5
        assert loaded.best_validation_reward == pytest.approx(4.2)
        assert loaded.config == config
        assert loaded.model_state_dict
        assert loaded.optimizer_state_dict
        assert loaded.training_config == {"lr": 3e-4, "epochs": 5}

    def test_config_reconstructed_as_dataclass(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        store = PickerStore()
        path = tmp_path / "cfg.pt"
        store.save_checkpoint(
            PickerSnapshot(
                model,
                optimizer,
                epoch=1,
                best_validation_reward=0.0,
                config=model.config,
                training_config={},
            ),
            path,
        )
        loaded = store.load_checkpoint(path)
        assert isinstance(loaded.config, DeckPickerConfig)
        assert loaded.config.embedding_dim == EMB_DIM
        assert loaded.config.d_model == EMB_DIM

    def test_weights_survive_roundtrip(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        store = PickerStore()
        path = tmp_path / "w.pt"
        store.save_checkpoint(
            PickerSnapshot(
                model,
                optimizer,
                epoch=1,
                best_validation_reward=1.0,
                config=model.config,
                training_config={},
            ),
            path,
        )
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
        model = _make_model()
        path = tmp_path / "no_training_config.pt"
        PickerStore().save_checkpoint(
            PickerSnapshot(
                model,
                torch.optim.AdamW(model.parameters()),
                epoch=1,
                best_validation_reward=0.0,
                config=model.config,
                training_config={},
            ),
            path,
        )
        payload = torch.load(path, weights_only=False)
        del payload["training_config"]
        torch.save(payload, path)
        with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
            PickerStore().load_checkpoint(path)

    def test_checkpoint_with_old_aux_head_refused(self, tmp_path):
        model = _make_model()
        path = tmp_path / "old_aux.pt"
        PickerStore().save_checkpoint(
            PickerSnapshot(
                model,
                torch.optim.AdamW(model.parameters()),
                epoch=1,
                best_validation_reward=0.0,
                config=model.config,
                training_config={},
            ),
            path,
        )
        payload = torch.load(path, weights_only=False)
        state = payload["model_state_dict"]
        for key in [k for k in state if k.startswith("pool_quality_head")]:
            state[key.replace("pool_quality_head", "aux_head")] = state.pop(key)
        torch.save(payload, path)
        with pytest.raises(MissingCheckpointEntry, match="pool_quality_head.weight"):
            PickerStore().load_checkpoint(path)


class TestFileNaming:
    def test_latest_and_best_share_schema(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        store = PickerStore()

        latest = tmp_path / "latest.pt"
        best = tmp_path / "best_20260520.pt"
        store.save_checkpoint(
            PickerSnapshot(
                model,
                optimizer,
                epoch=1,
                best_validation_reward=2.0,
                config=model.config,
                training_config={"lr": 3e-4},
            ),
            latest,
        )
        store.save_checkpoint(
            PickerSnapshot(
                model,
                optimizer,
                epoch=2,
                best_validation_reward=3.5,
                config=model.config,
                training_config={"lr": 3e-4},
            ),
            best,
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
    store.save_checkpoint(
        PickerSnapshot(
            model,
            torch.optim.Adam(model.parameters()),
            epoch=0,
            best_validation_reward=0.5,
            config=model.config,
            training_config={},
        ),
        path,
    )

    loaded = store.load_model(path, "cpu")

    assert isinstance(loaded, DeckPicker)
    assert not loaded.training
    assert loaded.config == model.config
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
