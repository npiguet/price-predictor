"""``train-scorer --vocab-path``: the vocabulary a Phase B run tokenizes its
cards with, which nothing but the flag or the resumed checkpoint names."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.checkpoints import load_training_checkpoint
from sealed.infrastructure.command_line import build_parser
from tests.unit.sealed.checkpoint_files import edit_checkpoint


def _train_scorer(*argv: object) -> int:
    args = build_parser().parse_args(["train-scorer", *map(str, argv)])
    return args.func(args)


@pytest.fixture
def paths(phase_b_setup, tmp_path) -> list[object]:
    return ["--outcomes-path", phase_b_setup["outcomes_file"],
            "--cards-path", phase_b_setup["cards_dir"], "--checkpoint-dir", tmp_path / "run"]


@pytest.fixture
def kickoff(phase_b_setup, paths) -> list[object]:
    """The flags of a fresh one-epoch Phase B run, all but ``--vocab-path``."""
    return [*paths, "--scorer-checkpoint", phase_b_setup["phase_a_checkpoint"],
            "--encoder-checkpoint", phase_b_setup["encoder_checkpoint"],
            "--card-encoder-lr", "1e-5", "--epochs", "1", "--batch-size", "4"]


def _recorded_vocabulary(run_dir: Path) -> str:
    return load_training_checkpoint(
        run_dir / "latest_phaseB.pt", DeckScorer).training_config["vocab_path"]


def test_a_fresh_phase_b_run_must_name_its_vocabulary(kickoff, capsys):
    assert _train_scorer(*kickoff) == 2
    assert capsys.readouterr().err == (
        "Error: --vocab-path is required to start a fresh Phase B run: it names the "
        "vocabulary the encoder was trained with.\n")


def test_a_phase_a_run_refuses_a_vocabulary(paths, capsys):
    assert _train_scorer(*paths, "--vocab-path", "vocab.txt") == 2
    assert capsys.readouterr().err == (
        "Error: --vocab-path has no effect on a Phase A run (no card is tokenized). "
        "Drop the flag.\n")


def test_a_vocabulary_that_is_not_there_is_named(kickoff, tmp_path, capsys):
    absent = tmp_path / "absent.txt"
    assert _train_scorer(*kickoff, "--vocab-path", absent) == 2
    assert "absent.txt" in capsys.readouterr().err


def test_a_resumed_run_reads_nothing_beside_the_encoder(kickoff, phase_b_setup, tmp_path):
    """The checkpoint carries the encoder and records where the vocabulary is."""
    assert _train_scorer(*kickoff, "--vocab-path", phase_b_setup["vocab_path"]) == 0
    shutil.rmtree(phase_b_setup["encoder_checkpoint"].parent)

    run = tmp_path / "run"
    assert _train_scorer("--resume", run / "latest_phaseB.pt") == 0
    assert _recorded_vocabulary(run) == str(phase_b_setup["vocab_path"])


def test_a_checkpoint_that_records_no_vocabulary_resumes_with_the_flag(
    kickoff, phase_b_setup, tmp_path, capsys,
):
    vocabulary = phase_b_setup["vocab_path"]
    assert _train_scorer(*kickoff, "--vocab-path", vocabulary) == 0
    run = tmp_path / "run"
    latest = run / "latest_phaseB.pt"
    edit_checkpoint(latest, lambda payload: payload["training_config"].pop("vocab_path"))
    capsys.readouterr()

    assert _train_scorer("--resume", latest) == 2
    assert capsys.readouterr().err == (
        f"Error: --resume {latest} records no vocabulary; pass --vocab-path "
        "<the vocabulary its encoder was trained with>.\n")
    assert _train_scorer("--resume", latest, "--vocab-path", vocabulary) == 0
    assert _recorded_vocabulary(run) == str(vocabulary)
