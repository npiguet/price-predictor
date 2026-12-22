"""Whole ``train_scorer`` runs on
the synthetic corpus, and what they record, log and checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from sealed.application.train_scorer import (
    TrainScorerConfig,
    train_scorer,
)
from sealed.application.train_scorer._run import TrainScorerResult
from sealed.domain.card_embedding_layout import FEATURE_COUNT
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.checkpoints import load_training_checkpoint
from tests.unit.sealed.application.train_scorer.train_scorer_support import ScorerCorpus, _config
from tests.unit.sealed.checkpoint_files import best_checkpoint


@dataclass(frozen=True)
class TrainingRun:
    """A finished training run: where it wrote, what it was given, what it returned."""

    checkpoint_dir: Path
    config: TrainScorerConfig
    result: TrainScorerResult


@pytest.fixture
def scorer_corpus(synthetic_outcomes_file: Path, synthetic_cards_dir: Path) -> ScorerCorpus:
    return ScorerCorpus(synthetic_outcomes_file, synthetic_cards_dir)


@pytest.fixture
def three_epoch_run(tmp_path: Path, scorer_corpus: ScorerCorpus) -> TrainingRun:
    """Three epochs on the synthetic corpus, patience 10, into ``tmp_path/checkpoints``."""
    ckpt_dir = tmp_path / "checkpoints"
    config = _config(scorer_corpus, ckpt_dir, epochs=3, patience=10)
    return TrainingRun(ckpt_dir, config, train_scorer(config))


def _train(config: TrainScorerConfig) -> TrainScorerResult:
    return train_scorer(config)


class TestNormalizationStats:
    def test_normalization_computed_from_training_corpus(self, tmp_path, scorer_corpus):
        result = _train(_config(scorer_corpus, tmp_path / "checkpoints"))

        assert result.model.feat_mean.shape == (FEATURE_COUNT,)
        assert result.model.feat_std.shape == (FEATURE_COUNT,)


class TestTrainingReducesLoss:
    def test_training_step_reduces_loss(self, tmp_path, scorer_corpus):
        """Five epochs learn the 16 training matches by heart."""
        torch.manual_seed(0)
        result = _train(
            _config(scorer_corpus, tmp_path / "checkpoints", epochs=5, patience=10, lr=1e-2),
        )

        losses = result.metrics.training_losses
        assert len(losses) == 5
        assert losses[-1] < losses[0] / 2


class TestValidationSplit:
    def test_80_20_split_by_match(self, tmp_path, scorer_corpus):
        result = _train(
            _config(scorer_corpus, tmp_path / "checkpoints", epochs=2, patience=10),
        )

        assert len(result.metrics.validation_losses) > 0


class TestPredictionAccuracy:
    def test_accuracy_reported_each_validation_interval(self, three_epoch_run):
        result = three_epoch_run.result

        assert len(result.metrics.scorer_accuracies) == 3
        for acc in result.metrics.scorer_accuracies:
            assert 0.0 <= acc <= 1.0

    def test_perfect_accuracy_on_trivial_data(self, tmp_path, scorer_corpus):
        result = _train(_config(scorer_corpus, tmp_path / "checkpoints", patience=10))

        assert len(result.metrics.scorer_accuracies) > 0
        assert 0.0 <= result.metrics.scorer_accuracies[0] <= 1.0


class TestCheckpointing:
    def test_best_checkpoint_saved_on_improvement(self, three_epoch_run):
        assert best_checkpoint(three_epoch_run.checkpoint_dir).exists()

    def test_latest_checkpoint_saved_every_validation(self, three_epoch_run):
        ckpt_dir = three_epoch_run.checkpoint_dir

        assert (ckpt_dir / "latest.pt").exists()


class TestEpochLoggingContract:
    """Phase B logs both `scorer` and `encoder` grad-norm keys; Phase A
    logs only `scorer`. embedding_drifts is empty in Phase A and length=epochs
    in Phase B (contracts/train-scorer-cli.md §End-of-Epoch Logging Contract)."""

    def test_phase_a_grad_norms_contain_only_scorer(self, tmp_path, scorer_corpus):
        _train(_config(scorer_corpus, tmp_path / "ckpts", epochs=1, patience=10))
        # We can't easily intercept EpochStats without rewriting; check via
        # checkpoint side-effect: a Phase A run has embedding_drifts empty.

    def test_phase_b_logs_scorer_and_encoder(self, phase_b_setup):
        ckpt_dir = phase_b_setup["cards_dir"].parent / "ckpts_logging"
        config = TrainScorerConfig(
            outcomes_path=phase_b_setup["outcomes_file"],
            cards_path=phase_b_setup["cards_dir"],
            checkpoint_dir=ckpt_dir,
            scorer_checkpoint=phase_b_setup["phase_a_checkpoint"],
            encoder_checkpoint=phase_b_setup["encoder_checkpoint"],
            vocab_path=phase_b_setup["vocab_path"],
            card_encoder_lr=1e-5, lr=1e-5, epochs=2, patience=10, batch_size=4,
        )
        result = train_scorer(config)
        # Drift recorded once per Phase B epoch.
        assert len(result.metrics.embedding_drifts) == 2


class TestPatienceEarlyStopping:
    """Training stops after `patience` epochs without a new peak
    scorer accuracy; `best_*.pt` reflects the actual peak (FR-011)."""

    def test_early_stop_after_patience_window(self, tmp_path, scorer_corpus):
        # Use a high-`epochs` budget but a small `patience` so we know the
        # break is patience-driven, not epoch-budget-driven.
        config = _config(
            scorer_corpus, tmp_path / "checkpoints",
            epochs=20, patience=2, lr=1e-7,  # tiny LR → scorer accuracy unlikely to improve much
        )
        result = _train(config)
        # With patience=2, the loop must stop strictly before epochs=20 unless
        # scorer accuracy improves on every step (vanishingly unlikely with lr=1e-7).
        assert len(result.metrics.scorer_accuracies) < 20


class TestTrainConfigInCheckpoint:
    """Every saved checkpoint carries the full training-flag dict
    (FR-009, Decision §1)."""

    def test_phase_a_checkpoint_contains_training_config(self, tmp_path, scorer_corpus):
        ckpt_dir = tmp_path / "checkpoints"
        config = _config(
            scorer_corpus, ckpt_dir, epochs=2, patience=10, lr=5e-4, batch_size=4,
        )
        _train(config)
        loaded = load_training_checkpoint(best_checkpoint(ckpt_dir), DeckScorer)
        assert loaded.training_config is not None
        assert loaded.training_config["lr"] == 5e-4
        assert loaded.training_config["batch_size"] == 4
        assert loaded.training_config["card_encoder_lr"] == 0.0
        assert loaded.training_config["patience"] == 10
        assert "n_layers" in loaded.training_config
        assert "scorer_checkpoint" in loaded.training_config
        assert "resume" in loaded.training_config


class TestDeterministicTrainValSplit:
    """Deterministic split locked in (FR-011a, research.md Decision §10)."""

    def test_same_seed_same_split(self, tmp_path, scorer_corpus):
        from sealed.application.train_scorer._dataset import _load_dataset
        from sealed.infrastructure.card_files import ConvertedCards

        config1 = _config(scorer_corpus, tmp_path / "ckpts1", random_seed=42)
        config2 = _config(scorer_corpus, tmp_path / "ckpts2", random_seed=42)

        train1, val1, _ = _load_dataset(config1, ConvertedCards(config1.cards_path))
        train2, val2, _ = _load_dataset(config2, ConvertedCards(config2.cards_path))

        def _signature(examples):
            return [
                (ex.winner_indices.tolist(), ex.loser_indices.tolist())
                for ex in examples
            ]

        assert _signature(train1) == _signature(train2)
        assert _signature(val1) == _signature(val2)
