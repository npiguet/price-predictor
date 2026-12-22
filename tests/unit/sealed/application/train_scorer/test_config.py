"""Unit tests for ``TrainScorerConfig``: its phase."""

from __future__ import annotations

from sealed.application.train_scorer import TrainScorerConfig


class TestPhaseProperty:
    def test_phase_a_when_card_encoder_lr_zero(self, tmp_path):
        config = TrainScorerConfig(
            outcomes_path=tmp_path / "outcomes.txt",
            cards_path=tmp_path / "cards",
            checkpoint_dir=tmp_path / "checkpoints",
        )
        assert config.card_encoder_lr == 0.0
        assert config.phase == "A"

    def test_phase_b_when_card_encoder_lr_nonzero(self, tmp_path):
        config = TrainScorerConfig(
            outcomes_path=tmp_path / "outcomes.txt",
            cards_path=tmp_path / "cards",
            checkpoint_dir=tmp_path / "checkpoints",
            card_encoder_lr=1e-7,
        )
        assert config.phase == "B"
