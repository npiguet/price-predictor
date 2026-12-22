"""``python -m sealed``'s run manifests: every subcommand declared, one written end to end.

The table and the ``build-decks`` runner stood in for are the package's private
``_main.RUN_MANIFESTS`` and ``_decks.run_build_decks``: a manifest's directory
and inputs are not reachable without running the command for real."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from price_predictor.infrastructure import run_manifest
from price_predictor.infrastructure.cli_run_manifest import READ_ONLY, subcommand_names
from sealed.infrastructure.command_line import _decks, build_parser, main
from sealed.infrastructure.command_line._main import RUN_MANIFESTS


@pytest.fixture(autouse=True)
def fixed_commits(monkeypatch):
    monkeypatch.setattr(
        run_manifest, "read_commits",
        lambda *_args, **_kw: {"repo": "abc1234", "forge": None, "dirty": True},
    )


def test_every_subcommand_is_declared():
    assert sorted(RUN_MANIFESTS) == sorted(subcommand_names(build_parser()))


def test_build_decks_writes_its_manifest_beside_the_decks(tmp_path: Path, monkeypatch):
    out = tmp_path / "decks-run" / "generated-decks.txt"

    def build_decks(args):
        Path(args.output).write_text("gen-2;RVR;A|B\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(_decks, "run_build_decks", build_decks)
    argv = ["build-decks", "--pools-path", str(tmp_path / "pools.txt"), "--label", "gen-2",
            "--checkpoint", str(tmp_path / "scorer.pt"), "--cards-path", str(tmp_path / "cards"),
            "--output", str(out)]

    with pytest.raises(SystemExit) as exit_:
        main(argv)

    assert exit_.value.code == 0
    document = json.loads((out.parent / "run.json").read_text(encoding="utf-8"))
    assert document["run"] == out.parent.resolve().as_posix()
    assert document["status"] == "finished"
    assert document["outcome"] == "exit 0"
    assert document["commands"] == ["python -m sealed " + " ".join(argv)]
    assert document["commits"] == {"repo": "abc1234", "forge": None, "dirty": True}
    assert document["inputs"] == [
        (tmp_path / name).resolve().as_posix() for name in ("pools.txt", "scorer.pt", "cards")
    ]
    assert document["purpose"] is None and document["continues"] == []


def test_a_command_failing_part_way_is_recorded_failed(tmp_path: Path, monkeypatch):
    out = tmp_path / "decks-run" / "generated-decks.txt"

    def build_decks(args):
        Path(args.output).write_text("gen-2;RVR;A|B\n", encoding="utf-8")
        return 2

    monkeypatch.setattr(_decks, "run_build_decks", build_decks)
    argv = ["build-decks", "--pools-path", "p",
                                      "--label", "x", "--checkpoint", "s.pt",
                                      "--cards-path", "c", "--output", str(out)]

    with pytest.raises(SystemExit) as exit_:
        main(argv)

    assert exit_.value.code == 2
    document = json.loads((out.parent / "run.json").read_text(encoding="utf-8"))
    assert (document["status"], document["outcome"]) == ("failed", "exit 2")


def test_a_refused_command_leaves_no_run_directory(tmp_path: Path, monkeypatch):
    out = tmp_path / "decks-run" / "generated-decks.txt"
    monkeypatch.setattr(_decks, "run_build_decks", lambda _args: 2)
    argv = ["build-decks", "--pools-path", "p",
                                      "--label", "x", "--checkpoint", "s.pt",
                                      "--cards-path", "c", "--output", str(out)]

    with pytest.raises(SystemExit):
        main(argv)

    assert not out.parent.exists()


def test_match_outcomes_records_in_its_effect_records_directory():
    args = build_parser().parse_args(
        ["match-outcomes", "--effect-records", "output/effects/gen3/records/2026-11-13-x"],
    )
    assert RUN_MANIFESTS["match-outcomes"].run_dir(args) == Path(
        "output/effects/gen3/records/2026-11-13-x",
    )


def test_generate_pools_resolves_the_set_placeholder():
    args = build_parser().parse_args(
        ["generate-pools", "--set", "RVR", "--pools-path", "output/sealed/gen1/pools/{set}"],
    )
    assert RUN_MANIFESTS["generate-pools"].run_dir(args) == Path(
        "output/sealed/gen1/pools/RVR",
    )


#: What a resumed scorer run finds recorded: it writes its checkpoints to ``run``.
_RECORDED = {
    "outcomes_path": "o.txt", "cards_path": "cards", "checkpoint_dir": "run",
    "card_embeddings_path": None, "card_encoder_lr": 0.0, "validation_fraction": 0.1,
}

_TRAINERS = pytest.mark.parametrize("command", ["train-scorer", "train-picker"])


def _resuming(monkeypatch, training_config: dict) -> None:
    """Every ``--resume`` checkpoint read holds ``training_config``."""
    monkeypatch.setattr(
        "sealed.infrastructure.checkpoints.load_training_checkpoint",
        lambda _path, _model_cls: SimpleNamespace(training_config=training_config, phase="A"),
    )


@_TRAINERS
def test_a_resumed_trainer_records_in_the_directory_its_checkpoint_recorded(monkeypatch, command):
    """Where the resumed run writes its checkpoints, wherever the checkpoint
    it resumes from sits."""
    _resuming(monkeypatch, _RECORDED)
    args = build_parser().parse_args([command, "--resume", "moved/latest.pt"])

    assert RUN_MANIFESTS[command].run_dir(args) == Path("run")


@_TRAINERS
def test_a_checkpoint_directory_given_on_resume_is_the_run_directory(monkeypatch, command):
    _resuming(monkeypatch, _RECORDED)
    args = build_parser().parse_args(
        [command, "--resume", "moved/latest.pt", "--checkpoint-dir", "given"])

    assert RUN_MANIFESTS[command].run_dir(args) == Path("given")


@_TRAINERS
def test_a_resume_checkpoint_that_cannot_be_read_has_no_manifest(tmp_path, command):
    """The trainer refuses the run, which writes nothing."""
    args = build_parser().parse_args([command, "--resume", str(tmp_path / "absent.pt")])

    assert RUN_MANIFESTS[command].run_dir(args) is None


def test_a_resumed_scorer_s_manifest_sits_beside_the_checkpoints_it_writes(
    tmp_path: Path, monkeypatch,
):
    run_dir = tmp_path / "run"
    _resuming(monkeypatch, {**_RECORDED, "checkpoint_dir": str(run_dir)})
    written: list[Path] = []
    monkeypatch.setattr(
        "sealed.application.train_scorer.train_scorer",
        lambda config: written.append(config.checkpoint_dir),
    )

    with pytest.raises(SystemExit) as exit_:
        main(["train-scorer", "--resume", str(tmp_path / "moved" / "latest.pt")])

    assert exit_.value.code == 0
    assert written == [run_dir]
    assert (run_dir / "run.json").is_file()
    assert not (tmp_path / "moved").exists()


@pytest.mark.parametrize("argv, vocabulary", [
    (["--resume", "run/latest_phaseB.pt"], "recorded.txt"),
    (["--resume", "run/latest_phaseB.pt", "--vocab-path", "given.txt"], "given.txt"),
    (["--scorer-checkpoint", "a.pt", "--vocab-path", "given.txt"], "given.txt"),
])
def test_a_scorer_run_lists_the_vocabulary_it_reads(monkeypatch, argv, vocabulary):
    _resuming(monkeypatch, {**_RECORDED, "vocab_path": "recorded.txt"})
    args = build_parser().parse_args(["train-scorer", *argv])
    assert vocabulary in map(str, RUN_MANIFESTS["train-scorer"].input_paths(args))


def test_analysis_writes_none():
    assert RUN_MANIFESTS["analyze-generated-decks"] is READ_ONLY
