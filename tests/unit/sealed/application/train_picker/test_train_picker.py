"""End-to-end tests of the train-picker use case (CPU, tiny fixtures)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from sealed.application.train_picker import TrainPickerConfig, train_picker
from tests.unit.sealed.application.train_picker.train_picker_support import (
    WIDTH,
    make_cards,
    make_picker_checkpoint,
    make_scorer_checkpoint,
    run_cli,
)


class TestUseCaseEndToEnd:
    def test_full_run_writes_checkpoints(self, tmp_path):
        scorer_path = tmp_path / "scorer.pt"
        cards_dir = tmp_path / "cardsfolder"
        ckpt_dir = tmp_path / "picker"
        make_scorer_checkpoint(scorer_path)
        names = make_cards(cards_dir)

        pools_path = tmp_path / "pools.txt"
        pools_path.write_text(
            "\n".join(f"SET;{'|'.join(names)}" for _ in range(5)) + "\n",
            encoding="utf-8",
        )

        config = TrainPickerConfig(
            pools_path=pools_path,
            scorer_checkpoint=scorer_path,
            cards_path=cards_dir,
            checkpoint_dir=ckpt_dir,
            epochs=2,
            batch_size=2,
            n_samples=4,
            patience=10,
            validation_fraction=0.2,
        )
        result = train_picker(config)

        from sealed.domain.deck_picker import DeckPicker
        from sealed.infrastructure.checkpoints import load_training_checkpoint
        latest = ckpt_dir / "latest.pt"
        assert latest.exists()
        assert result.best_path.exists()
        loaded = load_training_checkpoint(latest, DeckPicker)
        assert loaded.model.config.embedding_dim == WIDTH
        assert np.isfinite(result.best_validation_reward)
        assert loaded.training_config is not None

    def test_a_resumed_run_without_a_new_best_names_no_checkpoint(self, tmp_path, capsys):
        make_scorer_checkpoint(tmp_path / "scorer.pt")
        names = make_cards(tmp_path / "cardsfolder")
        (tmp_path / "pools.txt").write_text(f"SET;{'|'.join(names)}\n" * 5, encoding="utf-8")
        config = TrainPickerConfig(
            pools_path=tmp_path / "pools.txt", scorer_checkpoint=tmp_path / "scorer.pt",
            cards_path=tmp_path / "cardsfolder", checkpoint_dir=tmp_path / "picker",
            epochs=1, batch_size=2, n_samples=4, validation_fraction=0.2,
        )
        train_picker(config)
        latest = tmp_path / "picker" / "latest.pt"
        payload = torch.load(latest, weights_only=True)
        torch.save({**payload, "best_validation_reward": 1e9}, latest)

        result = train_picker(replace(config, resume=latest, epochs=2))

        assert result.best_path is None
        assert "best checkpoint: none written by this run" in capsys.readouterr().out

    def test_resumed_kl_run_keeps_its_reference_picker(self, tmp_path, monkeypatch):
        import sealed.application.train_picker._run as tp
        from sealed.domain.deck_picker import DeckPicker
        from sealed.infrastructure.checkpoints import load_training_checkpoint
        scorer_path = tmp_path / "scorer.pt"
        cards_dir = tmp_path / "cardsfolder"
        make_scorer_checkpoint(scorer_path)
        names = make_cards(cards_dir)
        pools_path = tmp_path / "pools.txt"
        pools_path.write_text(
            "\n".join(f"SET;{'|'.join(names)}" for _ in range(5)) + "\n",
            encoding="utf-8",
        )
        reference_path = tmp_path / "reference" / "best.pt"
        reference = make_picker_checkpoint(reference_path)
        references = []
        real_reference_picker = tp._reference_picker

        def recording(*a, **k):
            picker = real_reference_picker(*a, **k)
            references.append(picker)
            return picker

        monkeypatch.setattr(tp, "_reference_picker", recording)
        run_dir = tmp_path / "picker"
        assert run_cli([
            "train-picker", "--pools-path", str(pools_path),
            "--scorer-checkpoint", str(scorer_path), "--cards-path", str(cards_dir),
            "--checkpoint-dir", str(run_dir), "--picker-checkpoint", str(reference_path),
            "--kl-coef", "0.1", "--epochs", "1", "--batch-size", "2", "--n-samples", "4",
        ]) == 0
        assert run_cli([
            "train-picker", "--resume", str(run_dir / "latest.pt"), "--epochs", "2",
        ]) == 0

        resumed_reference = references[1]
        assert resumed_reference is not None
        for name, weights in reference.state_dict().items():
            assert torch.equal(resumed_reference.state_dict()[name].cpu(), weights), name
        recorded = load_training_checkpoint(run_dir / "latest.pt", DeckPicker).training_config
        assert recorded["picker_checkpoint"] == str(reference_path)
        assert recorded["kl_coef"] == 0.1

    def test_evals_per_epoch_validates_more_often(self, tmp_path, monkeypatch):
        # With 4 train pools / batch_size 2 = 2 steps/epoch, evals_per_epoch=2
        # validates after every step → 2 evals in one epoch (vs 1 at default).
        import sealed.application.train_picker._training_loop as loop
        scorer_path = tmp_path / "scorer.pt"
        cards_dir = tmp_path / "cardsfolder"
        make_scorer_checkpoint(scorer_path)
        names = make_cards(cards_dir)
        pools_path = tmp_path / "pools.txt"
        pools_path.write_text(
            "\n".join(f"SET;{'|'.join(names)}" for _ in range(5)) + "\n",
            encoding="utf-8",
        )

        calls = {"n": 0}
        real_validate = loop._validate

        def counting(*a, **k):
            calls["n"] += 1
            return real_validate(*a, **k)

        monkeypatch.setattr(loop, "_validate", counting)
        config = TrainPickerConfig(
            pools_path=pools_path, scorer_checkpoint=scorer_path,
            cards_path=cards_dir, checkpoint_dir=tmp_path / "picker",
            epochs=1, batch_size=2, n_samples=4, validation_fraction=0.2,
            evals_per_epoch=2, patience=10,
        )
        train_picker(config)
        assert calls["n"] == 2


class TestAuditorEndToEnd:
    def test_auditor_corr_present_with_auditor(self, tmp_path):
        scorer_path = tmp_path / "scorer.pt"
        auditor_path = tmp_path / "auditor.pt"
        cards_dir = tmp_path / "cardsfolder"
        make_scorer_checkpoint(scorer_path)
        make_scorer_checkpoint(auditor_path)
        names = make_cards(cards_dir)
        pools_path = tmp_path / "pools.txt"
        pools_path.write_text(
            "\n".join(f"SET;{'|'.join(names)}" for _ in range(5)) + "\n",
            encoding="utf-8",
        )
        from sealed.application.train_picker._pools import _prepare_pools
        from sealed.application.train_picker._scoring import _select_device
        from sealed.application.train_picker._validation import ValidationContext, _validate
        from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
        from sealed.infrastructure.card_files import ConvertedCards
        from sealed.infrastructure.checkpoints import load_scorer
        from sealed.infrastructure.corpus_files import read_pools

        # The use case runs cleanly with an auditor configured.
        config = TrainPickerConfig(
            pools_path=pools_path, scorer_checkpoint=scorer_path,
            auditor_scorer_checkpoint=auditor_path, cards_path=cards_dir,
            checkpoint_dir=tmp_path / "picker", epochs=1, batch_size=2, n_samples=4,
        )
        train_picker(config)

        # And _validate reports an auditor_corr when an auditor is supplied, None
        # when it is not (FR-030).
        device = _select_device()
        scorer = load_scorer(scorer_path, device)
        auditor = load_scorer(auditor_path, device)
        prepared = _prepare_pools(read_pools(pools_path), ConvertedCards(cards_dir))
        picker = DeckPicker(DeckPickerConfig(embedding_dim=WIDTH, d_model=WIDTH, n_heads=8))
        picker.to(device)
        with_aud = _validate(picker, prepared, ValidationContext(scorer, auditor, 2, device))
        without_aud = _validate(picker, prepared, ValidationContext(scorer, None, 2, device))
        assert with_aud.auditor_corr is not None
        assert without_aud.auditor_corr is None

    def test_auditor_width_mismatch_fails_fast(self, tmp_path):
        scorer_path = tmp_path / "scorer.pt"
        auditor_path = tmp_path / "auditor.pt"
        cards_dir = tmp_path / "cardsfolder"
        make_scorer_checkpoint(scorer_path, width=WIDTH)
        make_scorer_checkpoint(auditor_path, width=36)  # mismatched
        names = make_cards(cards_dir)
        pools_path = tmp_path / "pools.txt"
        pools_path.write_text(f"SET;{'|'.join(names)}\n", encoding="utf-8")
        config = TrainPickerConfig(
            pools_path=pools_path, scorer_checkpoint=scorer_path,
            auditor_scorer_checkpoint=auditor_path, cards_path=cards_dir,
            checkpoint_dir=tmp_path / "picker", epochs=1, batch_size=1, n_samples=2,
        )
        with pytest.raises(ValueError, match="wide") as raised:
            train_picker(config)
        assert "choose another checkpoint" in str(raised.value)
        assert "drop --resume" not in str(raised.value)



def test_picker_width_refusal_names_the_picker_remedy() -> None:
    from pathlib import Path

    from sealed.application.train_picker._resume import (
        _PICKER_REMEDY,
        _check_picker_width,
        _CheckpointWidth,
    )

    with pytest.raises(ValueError, match="drop --resume"):
        _check_picker_width(
            _CheckpointWidth(8, "--resume p.pt", _PICKER_REMEDY), 16, Path("cards"),
        )
