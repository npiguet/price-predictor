"""A resumed trainer's ``run.json`` lists the paths its checkpoint recorded,
beside the flags given: a resume is the one way to run without those flags.

The run-manifest table is read from the package's private ``_main``: the
paths a run would list are not reachable without running the trainer."""

from __future__ import annotations

from pathlib import Path

from sealed.infrastructure.command_line import build_parser
from sealed.infrastructure.command_line._main import RUN_MANIFESTS


class _Loaded:
    def __init__(self, training_config):
        self.training_config = training_config


def _parse(*argv: str):
    return build_parser().parse_args(list(argv))


def test_a_scorer_resume_lists_the_outcomes_cards_and_embeddings_it_recorded(monkeypatch):
    recorded = {"outcomes_path": "o.txt", "cards_path": "cards", "card_embeddings_path": "emb"}
    monkeypatch.setattr(
        "sealed.infrastructure.checkpoints.load_training_checkpoint",
        lambda _path, _model_cls: _Loaded(recorded),
    )
    args = _parse("train-scorer", "--resume", "run/latest.pt", "--cards-path", "given")

    inputs = RUN_MANIFESTS["train-scorer"].input_paths(args)

    assert {Path("o.txt"), Path("emb"), Path("given"), Path("run/latest.pt")} <= set(inputs)
    assert Path("cards") not in inputs, "a flag given wins over the recorded one"


def test_a_picker_resume_lists_the_pools_scorer_cards_and_reference_it_recorded(monkeypatch):
    recorded = {
        "pools_path": "p.txt", "scorer_checkpoint": "scorer.pt", "cards_path": "cards",
        "picker_checkpoint": "reference.pt",
    }
    monkeypatch.setattr(
        "sealed.infrastructure.checkpoints.load_training_checkpoint",
        lambda _path, _model_cls: _Loaded(recorded),
    )
    args = _parse("train-picker", "--resume", "run/latest.pt")

    inputs = RUN_MANIFESTS["train-picker"].input_paths(args)

    assert {
        Path("p.txt"), Path("scorer.pt"), Path("cards"), Path("reference.pt"),
        Path("run/latest.pt"),
    } <= set(inputs)


def test_a_resume_checkpoint_that_cannot_be_read_lists_the_flags_alone(tmp_path):
    args = _parse("train-scorer", "--resume", str(tmp_path / "absent.pt"), "--cards-path", "c")

    inputs = RUN_MANIFESTS["train-scorer"].input_paths(args)

    assert Path("c") in inputs and Path(tmp_path / "absent.pt") in inputs
