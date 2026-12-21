"""Unit tests for sealed CLI validation logic."""

from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from sealed.domain.deck_scorer import DeckScorer, ScorerConfig
from sealed.infrastructure.cli_decks import _parse_label, _parse_restarts
from sealed.infrastructure.cli_encode_cards import run_encode_cards
from sealed.infrastructure.cli_match_outcomes import run_match_outcomes
from sealed.infrastructure.cli_playtest_scorer import run_playtest_scorer
from sealed.infrastructure.cli_train_scorer import run_train_scorer
from sealed.infrastructure.match_worker_connector import DEFAULT_SIDE_B_DECKS_WEIGHT
from sealed.infrastructure.scorer_store import ScorerSnapshot, ScorerStore

#: Where the worker prerequisites check looks the JAR and ``java`` up.
CONNECTOR_JAR = "price_predictor.infrastructure.forge_classpath.resolve_connector_jar"
WHICH = "price_predictor.infrastructure.forge_classpath.shutil.which"
#: The supervisor ``run_match_outcomes`` starts.
SUPERVISOR = "sealed.application.match_outcomes.MatchOutcomeSupervisor"


@pytest.fixture(autouse=True)
def _workers_could_start():
    """The JAR and ``java`` exist, as far as these tests know (the
    check must not make a unit test depend on a built connector)."""
    with (
        patch(CONNECTOR_JAR),
        patch(WHICH, return_value="java"),
    ):
        yield


def _args(**overrides) -> Namespace:
    """Build a minimal argparse Namespace for run_match_outcomes.

    ``side_b_decks_weight`` is intentionally absent from defaults: the CLI
    uses ``argparse.SUPPRESS`` so the attribute is missing from ``args``
    when the user didn't pass the flag. Test cases that exercise an
    explicit weight pass ``side_b_decks_weight=N`` as an override.
    """
    defaults = {
        "workers": 1,
        "side_a_decks": None,
        "side_b_decks": None,
        "best_of": 7,
        "exclude_cards": None,
        "outcomes_dir": "out",
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _run_with_supervisor(args: Namespace) -> tuple[int, MagicMock]:
    """Run match-outcomes against a mock supervisor whose run collects
    something; returns the exit code and the mock supervisor class."""
    with patch(SUPERVISOR) as mock_sup:
        mock_sup.return_value.run.return_value = None
        mock_sup.return_value.collected_nothing = False
        rc = run_match_outcomes(args)
    return rc, mock_sup


class TestMatchOutcomesSideDecks:
    """``--side-a-decks`` / ``--side-b-decks`` / ``--side-b-decks-weight``
    are all optional; supervisor receives them as-is. Weight without
    ``--side-b-decks`` is rejected at argparse-validation time."""

    def test_no_paths_is_phase_0(self, tmp_path):
        rc, mock_sup = _run_with_supervisor(_args())
        assert rc == 0
        kwargs = mock_sup.call_args.kwargs
        assert kwargs["options"].decks.side_a is None
        assert kwargs["options"].decks.side_b is None
        assert kwargs["options"].decks.side_b_weight == DEFAULT_SIDE_B_DECKS_WEIGHT

    def test_side_a_path_forwarded(self, tmp_path):
        side_a = tmp_path / "side-a.txt"
        side_a.touch()
        rc, mock_sup = _run_with_supervisor(_args(side_a_decks=str(side_a)))
        assert rc == 0
        kwargs = mock_sup.call_args.kwargs
        assert kwargs["options"].decks.side_a == side_a
        assert kwargs["options"].decks.side_b is None

    def test_side_b_path_and_weight_forwarded(self, tmp_path):
        side_b = tmp_path / "side-b.txt"
        side_b.touch()
        rc, mock_sup = _run_with_supervisor(_args(
            side_b_decks=str(side_b), side_b_decks_weight=8,
        ))
        assert rc == 0
        kwargs = mock_sup.call_args.kwargs
        assert kwargs["options"].decks.side_b == side_b
        assert kwargs["options"].decks.side_b_weight == 8

    def test_weight_without_side_b_rejected(self, capsys):
        rc, mock_sup = _run_with_supervisor(_args(side_b_decks_weight=8))
        assert rc == 2
        mock_sup.assert_not_called()
        err = capsys.readouterr().err
        assert "--side-b-decks-weight" in err
        assert "--side-b-decks" in err


class TestMatchOutcomesBestOf:
    """--best-of default is 7; value is forwarded; odd+positive is enforced."""

    def test_default_is_seven(self):
        rc, mock_sup = _run_with_supervisor(_args())
        assert rc == 0
        kwargs = mock_sup.call_args.kwargs
        assert kwargs["best_of"] == 7

    def test_odd_values_accepted_including_large(self):
        for n in (1, 3, 7, 17, 101):
            rc, mock_sup = _run_with_supervisor(_args(best_of=n))
            assert rc == 0
            kwargs = mock_sup.call_args.kwargs
            assert kwargs["best_of"] == n

    def test_even_rejected(self, capsys):
        rc, mock_sup = _run_with_supervisor(_args(best_of=4))
        assert rc == 2
        mock_sup.assert_not_called()
        err = capsys.readouterr().err
        assert "positive odd integer" in err

    def test_zero_rejected(self, capsys):
        rc, mock_sup = _run_with_supervisor(_args(best_of=0))
        assert rc == 2
        mock_sup.assert_not_called()

    def test_negative_rejected(self, capsys):
        rc, mock_sup = _run_with_supervisor(_args(best_of=-3))
        assert rc == 2
        mock_sup.assert_not_called()


def _train_args(**overrides) -> Namespace:
    """Build a Namespace with every train-scorer flag at its sentinel default (the
    three required paths given)."""
    defaults: dict[str, object | None] = {
        "outcomes_path": "o.txt",
        "cards_path": "cards",
        "card_embeddings_path": None,
        "checkpoint_dir": "run",
        "resume": None,
        "scorer_checkpoint": None,
        "encoder_checkpoint": None,
        "epochs": None,
        "batch_size": None,
        "lr": None,
        "n_layers": None,
        "n_heads": None,
        "n_seeds": None,
        "d_ff": None,
        "mlp_hidden": None,
        "dropout": None,
        "card_encoder_lr": None,
        "patience": None,
        "validation_fraction": None,
        "random_seed": None,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _write_phase_a_checkpoint(path: Path) -> None:
    """Write a minimal Phase A checkpoint (no encoder fields)."""
    cfg = ScorerConfig()
    model = DeckScorer(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ScorerStore().save_checkpoint(
        ScorerSnapshot(
            model,
            optimizer,
            epoch=1,
            best_scorer_accuracy=0.5,
            config=cfg,
            training_config={
            "lr": 1e-5, "card_encoder_lr": 0.0, "validation_fraction": 0.2,
            "card_embeddings_path": None,
        },
        ),
        path,
    )


def _write_phase_b_checkpoint(path: Path) -> None:
    """Write a minimal Phase B checkpoint (with encoder fields)."""
    cfg = ScorerConfig()
    model = DeckScorer(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ScorerStore().save_checkpoint(
        ScorerSnapshot(
            model,
            optimizer,
            epoch=2,
            best_scorer_accuracy=0.6,
            config=cfg,
            encoder_state_dict={"layer.weight": torch.zeros(2, 3)},
            encoder_config={
            "d_model": 64, "n_layers": 1, "n_heads": 2, "ff_dim": 64,
            "max_seq_len": 16, "vocab_size": 32, "dropout": 0.0,
        },
            training_config={
            "lr": 2e-5, "card_encoder_lr": 1e-7, "patience": 10, "validation_fraction": 0.2,
            "card_embeddings_path": None,
        },
        ),
        path,
    )


class TestPlaytestScorerBestOf:
    """An even best-of is refused before any worker starts: the Java worker
    exits on it, and the playtest's supervisor would restart it forever."""

    @pytest.mark.parametrize("best_of", [0, 2, 4, -1])
    def test_even_or_non_positive_rejected(self, best_of, capsys):
        args = Namespace(
            resume=False, work_dir=None, best_of=best_of, checkpoint="c.pt",
            cards_path="cards", pools=1, workers=1, set_code=None,
        )
        with patch(
            "sealed.application.playtest_scorer.ScorerPlaytestUseCase"
        ) as mock_use_case:
            rc = run_playtest_scorer(args)
        assert rc == 2
        mock_use_case.assert_not_called()
        assert "positive odd integer" in capsys.readouterr().err


class TestTrainScorerCliRejections:
    """The run_train_scorer CLI layer rejects every invalid
    invocation shape with the contract's exact error messages."""

    def test_resume_without_best_scorer_accuracy_rejected(self, tmp_path, capsys):
        ckpt = tmp_path / "no_metric.pt"
        _write_phase_a_checkpoint(ckpt)
        payload = torch.load(ckpt, weights_only=False)
        del payload["best_scorer_accuracy"]
        torch.save(payload, ckpt)
        rc = run_train_scorer(_train_args(resume=str(ckpt)))
        assert rc == 2
        err = capsys.readouterr().err
        assert "has no 'best_scorer_accuracy' entry" in err
        assert "train-scorer" in err

    def test_resume_without_training_config_rejected_by_name(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        payload = torch.load(ckpt, weights_only=False)
        del payload["training_config"]
        torch.save(payload, ckpt)
        with patch("sealed.application.train_scorer.TrainScorerUseCase") as mock_use_case:
            rc = run_train_scorer(_train_args(resume=str(ckpt)))
        assert rc == 2
        mock_use_case.assert_not_called()
        assert "has no 'training_config' entry" in capsys.readouterr().err

    def test_resume_without_validation_fraction_rejected_by_name(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        cfg = ScorerConfig()
        model = DeckScorer(cfg)
        ScorerStore().save_checkpoint(
            ScorerSnapshot(
                model,
                torch.optim.Adam(model.parameters(), lr=1e-3),
                epoch=1,
                best_scorer_accuracy=0.5,
                config=cfg,
                training_config={"lr": 1e-5, "card_encoder_lr": 0.0, "val_fraction": 0.2},
            ),
            ckpt,
        )
        rc = run_train_scorer(_train_args(resume=str(ckpt)))
        assert rc == 2
        assert "has no 'validation_fraction' entry" in capsys.readouterr().err

    def test_resume_without_card_embeddings_path_rejected_by_name(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        cfg = ScorerConfig()
        model = DeckScorer(cfg)
        ScorerStore().save_checkpoint(
            ScorerSnapshot(
                model,
                torch.optim.Adam(model.parameters(), lr=1e-3),
                epoch=1,
                best_scorer_accuracy=0.5,
                config=cfg,
                training_config={"lr": 1e-5, "card_encoder_lr": 0.0, "validation_fraction": 0.2},
            ),
            ckpt,
        )
        rc = run_train_scorer(_train_args(resume=str(ckpt)))
        assert rc == 2
        assert "has no 'card_embeddings_path' entry" in capsys.readouterr().err

    def test_resume_without_card_encoder_lr_rejected_by_name(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        cfg = ScorerConfig()
        model = DeckScorer(cfg)
        ScorerStore().save_checkpoint(
            ScorerSnapshot(
                model,
                torch.optim.Adam(model.parameters(), lr=1e-3),
                epoch=1,
                best_scorer_accuracy=0.5,
                config=cfg,
                training_config={
                "lr": 1e-5, "validation_fraction": 0.2, "card_embeddings_path": None,
            },
            ),
            ckpt,
        )
        rc = run_train_scorer(_train_args(resume=str(ckpt)))
        assert rc == 2
        assert "has no 'card_encoder_lr' entry" in capsys.readouterr().err

    def test_resume_phase_a_with_phase_b_lr_rejected(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        rc = run_train_scorer(_train_args(resume=str(ckpt), card_encoder_lr=1e-7))
        assert rc == 2
        err = capsys.readouterr().err
        assert "is a Phase A checkpoint" in err
        assert "Phase B" in err

    def test_resume_phase_b_with_phase_a_lr_rejected(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_b.pt"
        _write_phase_b_checkpoint(ckpt)
        rc = run_train_scorer(_train_args(resume=str(ckpt), card_encoder_lr=0.0))
        assert rc == 2
        err = capsys.readouterr().err
        assert "is a Phase B checkpoint" in err
        assert "Phase A" in err

    def test_resume_phase_b_with_explicit_encoder_checkpoint_rejected(
        self, tmp_path, capsys,
    ):
        ckpt = tmp_path / "phase_b.pt"
        _write_phase_b_checkpoint(ckpt)
        encoder = tmp_path / "encoder.pt"
        encoder.touch()
        rc = run_train_scorer(_train_args(
            resume=str(ckpt),
            card_encoder_lr=1e-7,
            encoder_checkpoint=str(encoder),
        ))
        assert rc == 2
        err = capsys.readouterr().err
        assert "--encoder-checkpoint conflicts with --resume" in err

    def test_resume_and_scorer_checkpoint_mutually_exclusive(
        self, tmp_path, capsys,
    ):
        a = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(a)
        b = tmp_path / "phase_a_other.pt"
        _write_phase_a_checkpoint(b)
        rc = run_train_scorer(_train_args(
            resume=str(a),
            scorer_checkpoint=str(b),
        ))
        assert rc == 2
        err = capsys.readouterr().err
        assert "mutually exclusive" in err

    def test_scorer_checkpoint_with_architecture_flag_rejected(
        self, tmp_path, capsys,
    ):
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        rc = run_train_scorer(_train_args(
            scorer_checkpoint=str(ckpt),
            card_encoder_lr=1e-7,
            n_layers=3,
        ))
        assert rc == 2
        err = capsys.readouterr().err
        assert "--n-layers" in err
        assert "conflicts with --scorer-checkpoint" in err

    def test_resume_with_architecture_flag_names_resume(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        rc = run_train_scorer(_train_args(resume=str(ckpt), n_layers=3))
        assert rc == 2
        err = capsys.readouterr().err
        assert "--n-layers conflicts with --resume" in err
        assert "--scorer-checkpoint" not in err

    def test_bare_phase_b_lr_without_scorer_checkpoint_or_resume_rejected(self, capsys):
        rc = run_train_scorer(_train_args(card_encoder_lr=1e-7))
        assert rc == 2
        err = capsys.readouterr().err
        assert "requires either --scorer-checkpoint" in err
        assert "or --resume" in err

    def test_scorer_checkpoint_without_card_encoder_lr_rejected(self, tmp_path, capsys):
        """`--scorer-checkpoint` is Phase B-only; without `--card-encoder-lr` the
        run would silently start from that checkpoint and train as Phase A, which is never
        what the user wants (`--resume` is the Phase A continuation path)."""
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        rc = run_train_scorer(_train_args(scorer_checkpoint=str(ckpt)))
        assert rc == 2
        err = capsys.readouterr().err
        assert "--scorer-checkpoint is only valid" in err
        assert "Phase B" in err

    def test_explicit_encoder_checkpoint_in_phase_a_rejected(self, tmp_path, capsys):
        """Explicit `--encoder-checkpoint` with no Phase B intent is a foot-gun
        — silently a no-op in Phase A. Reject it."""
        encoder = tmp_path / "encoder.pt"
        encoder.touch()
        rc = run_train_scorer(_train_args(encoder_checkpoint=str(encoder)))
        assert rc == 2
        err = capsys.readouterr().err
        assert "--encoder-checkpoint has no effect on a Phase A run" in err


def _encode_cards_args(**overrides) -> Namespace:
    """Build a Namespace for run_encode_cards with sentinel defaults."""
    defaults: dict[str, object | None] = {
        "encoder_checkpoint": None,
        "scorer_checkpoint": None,
        "vocab_path": "vocab.txt",
        "cards_path": "cards",
        "card_embeddings_path": None,
        "clean": False,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


class TestEncodeCardsMutualExclusivity:
    """Explicit --encoder-checkpoint + --scorer-checkpoint rejected;
    --scorer-checkpoint alone (default --encoder-checkpoint) accepted (FR-013)."""

    def test_explicit_both_rejected(self, tmp_path, capsys):
        scorer = tmp_path / "phase_b.pt"
        scorer.touch()
        encoder = tmp_path / "encoder.pt"
        encoder.touch()
        rc = run_encode_cards(_encode_cards_args(
            encoder_checkpoint=str(encoder),
            scorer_checkpoint=str(scorer),
        ))
        assert rc == 2
        err = capsys.readouterr().err
        assert "mutually exclusive" in err

    def test_scorer_checkpoint_alone_accepted_through_check(
        self, tmp_path, capsys, phase_b_setup,
    ):
        """The mutual-exclusivity check must NOT trigger when only
        --scorer-checkpoint is passed (default --encoder-checkpoint is None)."""
        from sealed.application.train_scorer import TrainScorerConfig, TrainScorerUseCase

        # Need a Phase B checkpoint. Run a tiny Phase B to make one.
        ckpt_dir = phase_b_setup["cards_dir"].parent / "checkpoints_b"
        config = TrainScorerConfig(
            outcomes_path=phase_b_setup["outcomes_file"],
            cards_path=phase_b_setup["cards_dir"],
            checkpoint_dir=ckpt_dir,
            scorer_checkpoint=phase_b_setup["phase_a_checkpoint"],
            encoder_checkpoint=phase_b_setup["encoder_checkpoint"],
            card_encoder_lr=1e-5, lr=1e-5, epochs=1, patience=10, batch_size=4,
        )
        TrainScorerUseCase().execute(config)
        phase_b = ckpt_dir / config.best_checkpoint_name()

        rc = run_encode_cards(_encode_cards_args(
            scorer_checkpoint=str(phase_b),
            vocab_path=str(phase_b_setup["vocab_path"]),
            cards_path=str(phase_b_setup["cards_dir"]),
            clean=True,
        ))
        # No mutual-exclusivity error; rc should be 0 or 1 (errors-but-completed)
        assert rc in (0, 1)


class TestEncodeCardsPhaseARejected:
    """Scorer-checkpoint pointed at a Phase A checkpoint rejected
    with the contract's error message (FR-014)."""

    def test_phase_a_rejected_with_helpful_message(self, tmp_path, capsys):
        ckpt = tmp_path / "phase_a.pt"
        _write_phase_a_checkpoint(ckpt)
        rc = run_encode_cards(_encode_cards_args(
            scorer_checkpoint=str(ckpt),
        ))
        assert rc == 2
        err = capsys.readouterr().err
        assert "Phase A scorer checkpoint" in err
        assert "--encoder-checkpoint" in err


class TestParseRestarts:
    """``--restarts`` accepts a positive int or the literal 'color-pairs'."""

    def test_positive_integer(self):
        assert _parse_restarts("1") == 1
        assert _parse_restarts("4") == 4
        assert _parse_restarts("100") == 100

    def test_color_pairs_literal(self):
        assert _parse_restarts("color-pairs") == "color-pairs"

    def test_zero_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match=">= 1"):
            _parse_restarts("0")

    def test_negative_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match=">= 1"):
            _parse_restarts("-3")

    def test_unknown_string_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="positive integer"):
            _parse_restarts("foo")

    def test_unknown_string_includes_value_in_message(self):
        with pytest.raises(argparse.ArgumentTypeError, match="'random-init'"):
            _parse_restarts("random-init")


class TestParseLabel:
    """``--label`` is a non-empty string with no ';', '|', or whitespace."""

    def test_alphanum_hyphen_accepted(self):
        assert _parse_label("gen-2") == "gen-2"
        assert _parse_label("gen-3-experimental") == "gen-3-experimental"
        assert _parse_label("forge-best") == "forge-best"
        assert _parse_label("a") == "a"

    def test_empty_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
            _parse_label("")

    def test_semicolon_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="';' or '\\|'"):
            _parse_label("has;semi")

    def test_pipe_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="';' or '\\|'"):
            _parse_label("has|pipe")

    def test_whitespace_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="whitespace"):
            _parse_label("has space")

    def test_tab_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError, match="whitespace"):
            _parse_label("has\ttab")


class TestMatchOutcomesWorkerPrerequisites:
    """The JAR, ``java`` and the ``--exclude-cards`` file are checked
    before any worker starts, and a pool none of whose workers can start ends
    the run with an error instead of restarting forever."""

    def test_a_missing_exclude_cards_file_exits_before_any_supervisor(self, tmp_path, capsys):
        with patch(SUPERVISOR) as mock_sup, patch(CONNECTOR_JAR), \
                patch(WHICH, return_value="java"):
            rc = run_match_outcomes(_args(exclude_cards=str(tmp_path / "missing.txt")))
        assert rc == 2
        mock_sup.assert_not_called()
        assert "--exclude-cards" in capsys.readouterr().err

    def test_a_missing_java_exits_before_any_supervisor(self, capsys):
        with patch(SUPERVISOR) as mock_sup, patch(CONNECTOR_JAR), \
                patch(WHICH, return_value=None):
            rc = run_match_outcomes(_args())
        assert rc == 2
        mock_sup.assert_not_called()
        assert "Java not found" in capsys.readouterr().err

    def test_a_pool_that_cannot_start_ends_the_run_with_an_error(self, capsys):
        from price_predictor.infrastructure.forge_worker_pool import WorkerStartError

        with patch(SUPERVISOR) as mock_sup:
            mock_sup.return_value.run.side_effect = WorkerStartError("every slot failed")
            rc = run_match_outcomes(_args())
        assert rc == 2
        assert "every slot failed" in capsys.readouterr().err
