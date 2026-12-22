"""Unit tests for the train-picker CLI's argument validation."""

from __future__ import annotations

from tests.unit.sealed.application.train_picker.train_picker_support import (
    make_picker_checkpoint,
    run_cli,
)

# --------------------------------------------------------------------------- #
# CLI validation
# --------------------------------------------------------------------------- #

class TestCliValidation:
    def test_resume_and_picker_checkpoint_mutually_exclusive(self, capsys):
        code = run_cli([
            "train-picker", "--pools-path", "p.txt",
            "--resume", "a.pt", "--picker-checkpoint", "b.pt",
        ])
        assert code == 2
        assert "mutually exclusive" in capsys.readouterr().err

    def test_architecture_flag_rejected_on_resume(self, capsys):
        code = run_cli([
            "train-picker", "--pools-path", "p.txt",
            "--resume", "a.pt", "--n-layers", "6",
        ])
        assert code == 2
        assert "n-layers" in capsys.readouterr().err

    def test_kl_requires_picker_checkpoint(self, capsys):
        code = run_cli([
            "train-picker", "--pools-path", "p.txt", "--kl-coef", "0.1",
            "--scorer-checkpoint", "s.pt", "--cards-path", "c",
            "--checkpoint-dir", "run",
        ])
        assert code == 2
        assert "picker-checkpoint" in capsys.readouterr().err

    def test_resumed_kl_run_without_a_recorded_reference_is_refused(
        self, tmp_path, capsys,
    ):
        resumed = tmp_path / "run" / "latest.pt"
        make_picker_checkpoint(resumed, training_config={
            "pools_path": "p.txt", "scorer_checkpoint": "s.pt", "cards_path": "c",
            "checkpoint_dir": str(resumed.parent), "kl_coef": 0.1, "validation_fraction": 0.2,
            "card_embeddings_path": None,
            "picker_checkpoint": None,
        })
        code = run_cli(["train-picker", "--resume", str(resumed)])
        assert code == 2
        assert "--picker-checkpoint" in capsys.readouterr().err

    def test_resuming_a_checkpoint_without_validation_fraction_is_refused_by_name(
        self, tmp_path, capsys,
    ):
        resumed = tmp_path / "run" / "latest.pt"
        make_picker_checkpoint(resumed, training_config={
            "pools_path": "p.txt", "scorer_checkpoint": "s.pt", "cards_path": "c",
            "checkpoint_dir": str(resumed.parent), "val_fraction": 0.2,
        })
        code = run_cli(["train-picker", "--resume", str(resumed)])
        assert code == 2
        assert "'validation_fraction'" in capsys.readouterr().err

    def test_missing_pools_path(self, capsys):
        code = run_cli([
            "train-picker", "--scorer-checkpoint", "s.pt", "--cards-path", "c",
            "--checkpoint-dir", "run",
        ])
        assert code == 2
        assert "pools-path" in capsys.readouterr().err

    def test_missing_scorer_fails_fast(self, tmp_path, capsys):
        pools = tmp_path / "pools.txt"
        pools.write_text("SET;A|B\n", encoding="utf-8")
        code = run_cli([
            "train-picker", "--pools-path", str(pools),
            "--scorer-checkpoint", str(tmp_path / "nope.pt"),
            "--cards-path", str(tmp_path), "--checkpoint-dir", str(tmp_path / "run"),
        ])
        assert code == 2
        assert "scorer checkpoint not found" in capsys.readouterr().err.lower()
