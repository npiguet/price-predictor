"""Unit tests for the scorer's checkpoints: what a run's files hold and are
named, and the scorer, the run state and the card encoder a saved one reads
back as."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.domain.encoder_model import SealedEncoderConfig, SealedEncoderModel
from sealed.infrastructure.checkpoints import (
    RunCheckpoints,
    load_scorer,
    load_training_checkpoint,
)
from tests.unit.sealed.checkpoint_files import (
    edit_checkpoint,
    save_picker_checkpoint,
    save_scorer_checkpoint,
    scorer_run_config,
)


def _make_model() -> DeckScorer:
    return DeckScorer(ScorerConfig())


def _sealed_encoder() -> SealedEncoderModel:
    return SealedEncoderModel(SealedEncoderConfig(
        vocab_size=16, d_model=8, n_layers=1, n_heads=2, ff_dim=16,
        max_seq_len=8, dropout=0.0, n_pool_queries=2,
    ))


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


def _assert_same_weights(loaded: torch.nn.Module, saved: torch.nn.Module) -> None:
    for name, tensor in saved.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)


class TestCheckpointRoundTrip:
    def test_a_phase_a_checkpoint_reads_back_its_run_and_scorer(self, tmp_path):
        path = tmp_path / "test.pt"
        model = _make_model()
        save_scorer_checkpoint(
            path, model, epoch=5, best_scorer_accuracy=0.42,
            training_config={"lr": 1e-3, "epochs": 5},
        )

        loaded = load_training_checkpoint(path, DeckScorer)

        assert loaded.next_epoch == 6
        assert loaded.best == pytest.approx(0.42)
        assert loaded.training_config == {"lr": 1e-3, "epochs": 5}
        assert loaded.model.config == ScorerConfig()
        _assert_same_weights(loaded.model, model)
        assert loaded.phase == "A"
        assert loaded.card_encoder is None

    def test_a_phase_a_payload_holds_no_encoder_entry(self, tmp_path):
        path = tmp_path / "phase_a.pt"
        save_scorer_checkpoint(path, _make_model())

        assert list(torch.load(path, weights_only=False)) == [
            "model_state_dict", "optimizer_state_dict", "epoch", "best_scorer_accuracy",
            "training_config", "config",
        ]

    def test_a_phase_b_checkpoint_reads_back_its_card_encoder(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        encoder = _sealed_encoder()
        save_scorer_checkpoint(path, _make_model(), encoder, epoch=2)

        loaded = load_training_checkpoint(path, DeckScorer)

        assert loaded.phase == "B"
        assert isinstance(loaded.card_encoder, SealedEncoderModel)
        assert loaded.card_encoder.config == encoder.config
        _assert_same_weights(loaded.card_encoder, encoder)
        assert list(torch.load(path, weights_only=False)) == [
            "model_state_dict", "optimizer_state_dict", "epoch", "best_scorer_accuracy",
            "training_config", "encoder_state_dict", "encoder_config", "config",
        ]

    def test_a_price_encoder_reads_back_as_a_price_encoder(self, tmp_path):
        from price_predictor.domain.entities import TransformerConfig
        from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel

        path = tmp_path / "phase_b.pt"
        encoder = CardPriceTransformerModel(TransformerConfig(
            d_model=16, n_layers=1, n_heads=2, ff_dim=32, max_seq_len=8, vocab_size=16,
            dropout=0.0,
        ))
        save_scorer_checkpoint(path, _make_model(), encoder)

        loaded = load_training_checkpoint(path, DeckScorer).card_encoder

        assert isinstance(loaded, CardPriceTransformerModel)
        assert loaded.config == encoder.config
        _assert_same_weights(loaded, encoder)

    def test_feat_mean_std_buffers_survive_roundtrip(self, tmp_path):
        model = _make_model()
        model.feat_mean.copy_(torch.full((32,), 3.14))
        model.feat_std.copy_(torch.full((32,), 2.72))
        save_scorer_checkpoint(tmp_path / "test.pt", model)

        model2 = load_training_checkpoint(tmp_path / "test.pt", DeckScorer).model

        torch.testing.assert_close(model2.feat_mean, torch.full((32,), 3.14))
        torch.testing.assert_close(model2.feat_std, torch.full((32,), 2.72))

    def test_checkpoint_without_training_config_refused(self, tmp_path):
        path = _save_raw_payload(tmp_path / "no_training_config.pt", best_scorer_accuracy=0.6)
        with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
            load_training_checkpoint(path, DeckScorer)

    def test_checkpoint_without_best_scorer_accuracy_refused(self, tmp_path):
        path = _save_raw_payload(tmp_path / "no_metric.pt")
        with pytest.raises(MissingCheckpointEntry, match="'best_scorer_accuracy'"):
            load_training_checkpoint(path, DeckScorer)

    def test_a_picker_checkpoint_is_refused_as_a_scorer_checkpoint(self, tmp_path):
        path = tmp_path / "picker.pt"
        save_picker_checkpoint(path, DeckPicker(DeckPickerConfig(embedding_dim=34, n_heads=2)))

        with pytest.raises(MissingCheckpointEntry, match="is not a deck scorer checkpoint"):
            load_training_checkpoint(path, DeckScorer)
        with pytest.raises(MissingCheckpointEntry, match="is not a deck scorer checkpoint"):
            load_scorer(path, "cpu")

    def test_a_missing_file_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_training_checkpoint(tmp_path / "nowhere.pt", DeckScorer)


class TestRestoredOptimizer:
    def test_restore_puts_the_saved_state_into_a_new_optimizer(self, tmp_path):
        model = _make_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sum(parameter.sum() for parameter in model.parameters()).backward()
        optimizer.step()
        RunCheckpoints(scorer_run_config(tmp_path), model, optimizer).save(
            0, 0.5, new_best=False,
        )

        loaded = load_training_checkpoint(tmp_path / "latest.pt", DeckScorer)
        restored = torch.optim.AdamW(loaded.model.parameters(), lr=1e-3)
        loaded.restore(restored, torch.device("cpu"))

        saved_steps = [slot["step"] for slot in optimizer.state.values()]
        assert saved_steps
        assert [slot["step"] for slot in restored.state.values()] == saved_steps

    def test_a_checkpoint_without_optimizer_state_leaves_the_optimizer_as_built(self, tmp_path):
        path = tmp_path / "bare.pt"
        save_scorer_checkpoint(path, _make_model())
        edit_checkpoint(path, lambda payload: payload.update(optimizer_state_dict={}))
        loaded = load_training_checkpoint(path, DeckScorer)
        optimizer = torch.optim.AdamW(loaded.model.parameters(), lr=1e-3)

        loaded.restore(optimizer, torch.device("cpu"))

        assert not optimizer.state


class TestPhaseBSealedEncoderEntries:
    """A Phase B checkpoint's sealed encoder is refused, by the part it
    lacks, unless it holds every part of the sealed encoder."""

    @staticmethod
    def _save(path: Path, rename: tuple[str, str]) -> None:
        """A Phase B checkpoint whose sealed encoder's ``old`` keys are named ``new``."""
        old, new = rename
        save_scorer_checkpoint(path, _make_model(), _sealed_encoder())

        def renamed(payload: dict[str, Any]) -> None:
            payload["encoder_state_dict"] = {
                key.replace(old, new, 1): value
                for key, value in payload["encoder_state_dict"].items()
            }

        edit_checkpoint(path, renamed)

    def test_a_whole_sealed_encoder_loads_with_its_heads(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        save_scorer_checkpoint(path, _make_model(), _sealed_encoder())

        encoder = load_training_checkpoint(path, DeckScorer).card_encoder

        assert any(key.startswith("label_heads.") for key in encoder.state_dict())

    def test_heads_under_another_name_are_refused_by_the_missing_name(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        self._save(path, rename=("label_heads.", "other_heads."))

        with pytest.raises(MissingCheckpointEntry, match=r"'label_heads\.play_score\.\*'"):
            load_training_checkpoint(path, DeckScorer)

    def test_a_label_head_under_another_name_is_refused_by_its_name(self, tmp_path):
        path = tmp_path / "phase_b.pt"
        self._save(path, rename=("label_heads.draw_score.", "label_heads.other_score."))

        with pytest.raises(MissingCheckpointEntry, match=r"'label_heads\.draw_score\.\*'"):
            load_training_checkpoint(path, DeckScorer)


def _run(run_dir: Path, encoder: torch.nn.Module | None = None, **flags: Any) -> RunCheckpoints:
    """The checkpoints of a run in ``run_dir`` configured with ``flags``; a
    Phase B run's when it trains ``encoder``."""
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return RunCheckpoints(scorer_run_config(run_dir, **flags), model, optimizer, encoder)


def _files(run_dir: Path) -> list[str]:
    return sorted(path.name for path in run_dir.iterdir())


class TestRunCheckpoints:
    def test_the_directory_is_created_with_the_run(self, tmp_path):
        _run(tmp_path / "runs" / "one")

        assert (tmp_path / "runs" / "one").is_dir()

    def test_an_epoch_that_is_no_new_best_writes_latest_only(self, tmp_path):
        checkpoints = _run(tmp_path)

        checkpoints.save(1, 0.5, new_best=False)

        assert load_training_checkpoint(tmp_path / "latest.pt", DeckScorer).next_epoch == 2
        assert not checkpoints.best_path.exists()

    def test_a_new_best_writes_the_same_payload_to_latest_and_best(self, tmp_path):
        checkpoints = _run(tmp_path, lr=1e-3)

        checkpoints.save(2, 0.8, new_best=True)

        for path in (tmp_path / "latest.pt", checkpoints.best_path):
            loaded = load_training_checkpoint(path, DeckScorer)
            assert (loaded.next_epoch, loaded.best) == (3, 0.8)
            assert loaded.training_config["lr"] == 1e-3

    def test_the_run_records_its_config_with_paths_as_strings(self, tmp_path):
        checkpoints = _run(tmp_path, epochs=7)

        checkpoints.save(0, 0.5, new_best=False)

        recorded = load_training_checkpoint(tmp_path / "latest.pt", DeckScorer).training_config
        assert (recorded["checkpoint_dir"], recorded["epochs"]) == (str(tmp_path), 7)
        assert list(recorded)[:3] == ["outcomes_path", "cards_path", "checkpoint_dir"]


class TestFileNames:
    def test_the_best_file_is_named_for_the_architecture_and_the_learning_rate(self, tmp_path):
        scorer = DeckScorer(ScorerConfig(
            n_layers=3, n_heads=8, n_seeds=2, d_ff=2048, mlp_hidden=128,
        ))
        optimizer = torch.optim.Adam(scorer.parameters(), lr=1e-3)
        checkpoints = RunCheckpoints(scorer_run_config(tmp_path, lr=5e-4), scorer, optimizer)

        checkpoints.save(0, 0.5, new_best=True)

        assert _files(tmp_path) == ["best_l3_h8_s2_ff2048_mlp128_lr0.0005.pt", "latest.pt"]

    def test_a_phase_b_run_overwrites_no_phase_a_file_of_its_directory(self, tmp_path):
        """The Phase A files survive a Phase B run unmodified, so a
        regression is reverted by switching back to them (SC-003)."""
        _run(tmp_path, lr=1e-5).save(0, 0.5, new_best=True)

        _run(tmp_path, _sealed_encoder(), lr=1e-5, card_encoder_lr=1e-7).save(
            0, 0.5, new_best=True,
        )

        assert _files(tmp_path) == [
            "best_l6_h4_s4_ff1088_mlp256_lr1e-05.pt",
            "best_phaseB_l6_h4_s4_ff1088_mlp256_lr1e-05_cenclr1e-07.pt",
            "latest.pt", "latest_phaseB.pt",
        ]

    @pytest.mark.parametrize(("weighting", "suffix"), [
        ("none", ""), ("linear", "_mwlin"), ("log", "_mwlog"),
    ])
    def test_a_margin_weighted_run_overwrites_no_unweighted_file(
        self, tmp_path, weighting, suffix,
    ):
        _run(tmp_path, lr=1e-5, margin_weighting=weighting).save(0, 0.5, new_best=True)

        assert _files(tmp_path) == [
            f"best_l6_h4_s4_ff1088_mlp256_lr1e-05{suffix}.pt", f"latest{suffix}.pt",
        ]


#: A scorer smaller than the trainer's default architecture flags describe.
_SMALL = {"n_layers": 1, "n_heads": 2, "n_seeds": 2, "d_ff": 32, "mlp_hidden": 16, "dropout": 0.0}


class TestARunStartedFromACheckpoint:
    """A Phase B run starts from a Phase A scorer of any architecture, while
    the trainer's architecture flags, refused beside the starting checkpoint,
    keep their defaults: the run's files and record name the scorer trained."""

    @staticmethod
    def _saved(run_dir: Path) -> RunCheckpoints:
        scorer = DeckScorer(ScorerConfig(**_SMALL))
        optimizer = torch.optim.Adam(scorer.parameters(), lr=1e-3)
        config = scorer_run_config(run_dir, lr=1e-5, card_encoder_lr=1e-6)
        checkpoints = RunCheckpoints(config, scorer, optimizer, _sealed_encoder())
        checkpoints.save(0, 0.5, new_best=True)
        return checkpoints

    def test_the_best_file_is_named_for_the_scorer_the_run_trains(self, tmp_path):
        best = self._saved(tmp_path).best_path

        assert best.name == "best_phaseB_l1_h2_s2_ff32_mlp16_lr1e-05_cenclr1e-06.pt"

    def test_the_record_names_the_architecture_of_the_scorer_saved_beside_it(self, tmp_path):
        best = self._saved(tmp_path).best_path

        recorded = load_training_checkpoint(best, DeckScorer).training_config
        assert {name: recorded[name] for name in _SMALL} == _SMALL
        assert (recorded["lr"], recorded["card_encoder_lr"]) == (1e-5, 1e-6)


def test_load_scorer_is_the_saved_scorer_in_eval_mode_on_the_device(tmp_path):
    model = _make_model()
    path = tmp_path / "scorer.pt"
    save_scorer_checkpoint(path, model)

    loaded = load_scorer(path, "cpu")

    assert isinstance(loaded, DeckScorer)
    assert not loaded.training
    assert loaded.config == ScorerConfig()
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
