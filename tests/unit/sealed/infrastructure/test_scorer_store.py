"""Unit tests for scorer checkpoint save/load round-trip."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.scorer_store import ScorerSnapshot, ScorerStore


def _make_model() -> DeckScorer:
    return DeckScorer(ScorerConfig())


def _snapshot(
    model: DeckScorer, epoch: int = 1, accuracy: float = 0.5, **extra: Any,
) -> ScorerSnapshot:
    """``model`` with a fresh Adam optimizer and the default ``ScorerConfig``,
    as a scorer checkpoint saves it; ``extra`` sets the other fields."""
    extra.setdefault("training_config", {})
    return ScorerSnapshot(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-3),
        epoch=epoch,
        best_scorer_accuracy=accuracy,
        config=ScorerConfig(),
        **extra,
    )


def _round_tripped(model: DeckScorer, path: Path) -> DeckScorer:
    """A new scorer holding the weights ``model`` saved to ``path``."""
    store = ScorerStore()
    store.save_checkpoint(_snapshot(model, accuracy=1.0), path)
    reloaded = _make_model()
    reloaded.load_state_dict(store.load_checkpoint(path).model_state_dict)
    return reloaded


def _save_raw_payload(path: Path, **entries: Any) -> Path:
    """A hand-written scorer payload holding the weights, the config and ``entries``."""
    torch.save(
        {
            "model_state_dict": _make_model().state_dict(),
            "optimizer_state_dict": {},
            "epoch": 7,
            "config": {"d_model": 544, "n_layers": 2, "n_heads": 4,
                       "n_seeds": 4, "d_ff": 1088, "mlp_hidden": 256},
            **entries,
        },
        path,
    )
    return path


class TestCheckpointRoundTrip:
    def test_save_and_load_all_fields(self, tmp_path):
        store = ScorerStore()
        path = tmp_path / "test.pt"
        store.save_checkpoint(
            _snapshot(
                _make_model(), epoch=5, accuracy=0.42,
                training_config={"lr": 1e-3, "epochs": 5},
            ),
            path,
        )

        loaded = store.load_checkpoint(path)
        assert loaded.epoch == 5
        assert loaded.best_scorer_accuracy == pytest.approx(0.42)
        assert loaded.config == ScorerConfig()
        assert loaded.model_state_dict
        assert loaded.optimizer_state_dict
        assert loaded.training_config == {"lr": 1e-3, "epochs": 5}
        assert loaded.encoder_state_dict is None
        assert loaded.encoder_config is None

    def test_phase_a_omits_encoder_keys(self, tmp_path):
        """Phase A: encoder fields absent in ``LoadedScorerCheckpoint``."""
        store = ScorerStore()
        path = tmp_path / "phase_a.pt"
        store.save_checkpoint(_snapshot(_make_model()), path)

        loaded = store.load_checkpoint(path)
        assert loaded.encoder_state_dict is None
        assert loaded.encoder_config is None

    def test_phase_b_round_trip(self, tmp_path):
        """Phase B: encoder fields persist."""
        store = ScorerStore()
        path = tmp_path / "phase_b.pt"

        encoder_state_dict = {"layer.weight": torch.randn(3, 4)}
        encoder_config = {"d_model": 256, "n_layers": 2}
        training_config = {"lr": 1e-5, "card_encoder_lr": 1e-7, "patience": 5}

        store.save_checkpoint(
            _snapshot(
                _make_model(), epoch=2, accuracy=0.6,
                encoder_state_dict=encoder_state_dict,
                encoder_config=encoder_config,
                training_config=training_config,
            ),
            path,
        )

        loaded = store.load_checkpoint(path)
        assert loaded.encoder_state_dict is not None
        torch.testing.assert_close(
            loaded.encoder_state_dict["layer.weight"],
            encoder_state_dict["layer.weight"],
        )
        assert loaded.encoder_config == encoder_config
        assert loaded.training_config == training_config

    def test_model_weights_survive_roundtrip(self, tmp_path):
        model = _make_model()

        model2 = _round_tripped(model, tmp_path / "test.pt")

        for p1, p2 in zip(model.parameters(), model2.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_feat_mean_std_buffers_survive_roundtrip(self, tmp_path):
        model = _make_model()
        model.feat_mean.copy_(torch.full((32,), 3.14))
        model.feat_std.copy_(torch.full((32,), 2.72))

        model2 = _round_tripped(model, tmp_path / "test.pt")

        torch.testing.assert_close(model2.feat_mean, torch.full((32,), 3.14))
        torch.testing.assert_close(model2.feat_std, torch.full((32,), 2.72))

    def test_checkpoint_without_training_config_refused(self, tmp_path):
        path = _save_raw_payload(tmp_path / "no_training_config.pt", best_scorer_accuracy=0.6)
        with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
            ScorerStore().load_checkpoint(path)

    def test_checkpoint_without_best_scorer_accuracy_refused(self, tmp_path):
        path = _save_raw_payload(tmp_path / "no_metric.pt")
        with pytest.raises(MissingCheckpointEntry, match="'best_scorer_accuracy'"):
            ScorerStore().load_checkpoint(path)


class TestPhaseBSealedEncoderEntries:
    """A Phase B checkpoint's sealed encoder is refused, by the part it
    lacks, unless it holds every part of the sealed encoder."""

    @staticmethod
    def _save(path, rename: tuple[str, str] | None = None) -> None:
        from dataclasses import asdict

        from sealed.domain.encoder_model import SealedEncoderConfig, SealedEncoderModel

        encoder_config = SealedEncoderConfig(
            vocab_size=16, d_model=8, n_layers=1, n_heads=2, ff_dim=16,
            max_seq_len=8, dropout=0.0, n_pool_queries=2,
        )
        state = SealedEncoderModel(encoder_config).state_dict()
        if rename is not None:
            old, new = rename
            state = {key.replace(old, new, 1): value for key, value in state.items()}
        ScorerStore().save_checkpoint(
            _snapshot(
                _make_model(), epoch=0,
                encoder_state_dict=state, encoder_config=asdict(encoder_config),
            ),
            path,
        )

    def test_a_whole_sealed_encoder_loads(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        self._save(path)

        loaded = ScorerStore().load_checkpoint(path)

        assert any(key.startswith("label_heads.") for key in loaded.encoder_state_dict)

    def test_heads_under_another_name_are_refused_by_the_missing_name(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        self._save(path, rename=("label_heads.", "other_heads."))

        with pytest.raises(MissingCheckpointEntry, match=r"'label_heads\.play_score\.\*'"):
            ScorerStore().load_checkpoint(path)

    def test_a_label_head_under_another_name_is_refused_by_its_name(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        self._save(path, rename=("label_heads.draw_score.", "label_heads.other_score."))

        with pytest.raises(MissingCheckpointEntry, match=r"'label_heads\.draw_score\.\*'"):
            ScorerStore().load_checkpoint(path)


class TestFileNaming:
    def test_latest_and_best_paths(self, tmp_path):
        model = _make_model()
        store = ScorerStore()

        latest = tmp_path / "latest.pt"
        best = tmp_path / "best.pt"
        store.save_checkpoint(_snapshot(model, epoch=1, accuracy=0.5), latest)
        store.save_checkpoint(_snapshot(model, epoch=2, accuracy=0.8), best)

        assert latest.exists()
        assert best.exists()

        loaded_latest = store.load_checkpoint(latest)
        loaded_best = store.load_checkpoint(best)
        assert loaded_latest.epoch == 1
        assert loaded_best.epoch == 2


def test_load_model_is_the_saved_scorer_in_eval_mode_on_the_device(tmp_path):
    model = _make_model()
    store = ScorerStore()
    path = tmp_path / "scorer.pt"
    store.save_checkpoint(_snapshot(model, epoch=0), path)

    loaded = store.load_model(path, "cpu")

    assert isinstance(loaded, DeckScorer)
    assert not loaded.training
    assert loaded.config == ScorerConfig()
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
