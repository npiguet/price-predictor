"""Unit tests for resuming a trainer: the value each resumable flag takes, the
recorded config it is read from, and the refusals, in their order."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sealed.infrastructure.resume import (
    ResumableFlags,
    ResumeRefused,
    recorded_config,
    resumed_input_paths,
)


@dataclass
class _Config:
    """A trainer config: two paths a run cannot start without, one it can,
    and three settings."""

    corpus_path: Path
    run_dir: Path
    embeddings_path: Path | None = None
    lr: float = 0.5
    validation_fraction: float = 0.1
    agents: tuple[str, ...] = field(default_factory=lambda: ("a",))


_FLAGS = ResumableFlags(
    ("corpus_path", "run_dir", "embeddings_path", "lr", "validation_fraction"),
    paths=frozenset({"corpus_path", "run_dir", "embeddings_path"}),
    required_paths=("corpus_path", "run_dir"),
    required_entries=("lr",),
)

#: What a resumed run of ``_Config`` finds recorded.
_RECORDED = {
    "corpus_path": "rec/corpus", "run_dir": "rec/run", "embeddings_path": None, "lr": 0.25,
    "validation_fraction": 0.2, "card_embeddings_path": None, "agents": ("a", "b"),
}


def _args(**given: Any) -> Namespace:
    flags = {
        "resume": None, "corpus_path": None, "run_dir": None, "embeddings_path": None,
        "lr": None, "validation_fraction": None,
    }
    return Namespace(**{**flags, **given})


def _loading(training_config: dict[str, Any]):
    """A loader whose checkpoint recorded ``training_config``."""
    return lambda _path: SimpleNamespace(training_config=training_config, name="loaded")


def _never_loaded(_path: Path):
    raise AssertionError("no checkpoint is read without --resume")


class TestTheValueAFlagTakes:
    def test_a_fresh_run_takes_the_flags_given_then_the_config_defaults(self):
        resumed = _FLAGS.resolve(
            _args(corpus_path="c", run_dir="r", lr=0.75), _Config, _never_loaded,
        )

        assert resumed.values == {
            "corpus_path": Path("c"), "run_dir": Path("r"), "embeddings_path": None,
            "lr": 0.75, "validation_fraction": 0.1,
        }
        assert resumed.checkpoint is None
        assert resumed.recorded("agents") is None

    def test_a_resumed_run_takes_what_its_checkpoint_recorded(self):
        resumed = _FLAGS.resolve(_args(resume="rec/run/latest.pt"), _Config, _loading(_RECORDED))

        assert resumed.values == {
            "corpus_path": Path("rec/corpus"), "run_dir": Path("rec/run"),
            "embeddings_path": None, "lr": 0.25, "validation_fraction": 0.2,
        }
        assert resumed.checkpoint.name == "loaded"
        assert resumed.recorded("agents") == ("a", "b")
        assert resumed.recorded("never_recorded") is None

    def test_a_flag_given_wins_over_the_recorded_value(self):
        resumed = _FLAGS.resolve(
            _args(resume="x.pt", lr=0.75, embeddings_path="emb"), _Config, _loading(_RECORDED),
        )

        assert resumed.values["lr"] == 0.75
        assert resumed.values["embeddings_path"] == Path("emb")
        assert resumed.values["corpus_path"] == Path("rec/corpus")

    def test_a_value_recorded_as_none_falls_back_to_the_config_default(self):
        recorded = {**_RECORDED, "validation_fraction": None}

        resumed = _FLAGS.resolve(_args(resume="x.pt"), _Config, _loading(recorded))

        assert resumed.values["validation_fraction"] == 0.1

    def test_the_values_build_the_config(self):
        resumed = _FLAGS.resolve(_args(resume="x.pt"), _Config, _loading(_RECORDED))

        assert _Config(**resumed.values).run_dir == Path("rec/run")


class TestRefusals:
    def test_a_fresh_run_without_a_required_path_names_every_missing_flag(self):
        with pytest.raises(ResumeRefused) as refused:
            _FLAGS.resolve(_args(embeddings_path="emb"), _Config, _never_loaded)

        assert str(refused.value) == (
            "--corpus-path, --run-dir required (a resumed run inherits them from "
            "its checkpoint)."
        )

    def test_a_resumed_run_is_refused_only_the_paths_it_did_not_record(self):
        recorded = {**_RECORDED, "corpus_path": None}

        with pytest.raises(ResumeRefused, match=r"^--corpus-path required"):
            _FLAGS.resolve(_args(resume="x.pt"), _Config, _loading(recorded))

        given = _FLAGS.resolve(_args(resume="x.pt", corpus_path="c"), _Config, _loading(recorded))
        assert given.values["corpus_path"] == Path("c")

    def test_a_missing_checkpoint_is_refused_with_the_loader_s_message(self):
        def load(path: Path):
            raise FileNotFoundError(f"no checkpoint at {path}")

        with pytest.raises(ResumeRefused) as refused:
            _FLAGS.resolve(_args(resume="gone.pt"), _Config, load)

        assert str(refused.value) == "no checkpoint at gone.pt"

    @pytest.mark.parametrize("entry", ["validation_fraction", "card_embeddings_path", "lr"])
    def test_a_recorded_config_without_an_entry_a_resumed_run_reads_is_refused(self, entry):
        recorded = {key: value for key, value in _RECORDED.items() if key != entry}

        with pytest.raises(ResumeRefused) as refused:
            _FLAGS.resolve(_args(resume="x.pt"), _Config, _loading(recorded))

        assert str(refused.value) == (
            f"Checkpoint x.pt has no '{entry}' entry. Train again instead of resuming it."
        )

    def test_a_missing_entry_is_refused_before_a_missing_path(self):
        recorded = {
            key: value for key, value in _RECORDED.items()
            if key not in ("validation_fraction", "corpus_path")
        }

        with pytest.raises(ResumeRefused, match="'validation_fraction'"):
            _FLAGS.resolve(_args(resume="x.pt"), _Config, _loading(recorded))

    def test_another_failure_of_the_loader_is_not_a_refusal(self):
        def load(_path: Path):
            raise RuntimeError("corrupt")

        with pytest.raises(RuntimeError, match="corrupt"):
            _FLAGS.resolve(_args(resume="x.pt"), _Config, load)


class TestRecordedConfig:
    def test_every_field_is_recorded_a_path_as_its_string(self):
        config = _Config(Path("c") / "corpus", Path("r"), lr=0.75)

        assert recorded_config(config) == {
            "corpus_path": str(Path("c") / "corpus"), "run_dir": "r", "embeddings_path": None,
            "lr": 0.75, "validation_fraction": 0.1, "agents": ("a",),
        }

    def test_what_a_run_records_resumes_it_with_the_same_values(self):
        config = _Config(Path("c"), Path("r"), Path("emb"), lr=0.75, validation_fraction=0.3)
        recorded = {**recorded_config(config), "card_embeddings_path": None}

        resumed = _FLAGS.resolve(_args(resume="r/latest.pt"), _Config, _loading(recorded))

        assert _Config(**resumed.values) == config


class TestResumedInputPaths:
    def test_a_flag_given_wins_and_the_rest_come_from_the_resumed_checkpoint(self):
        args = _args(resume="x.pt", corpus_path="given")

        paths = resumed_input_paths(
            args, ("corpus_path", "run_dir", "embeddings_path"), _loading(_RECORDED),
        )

        assert paths == ["given", "rec/run"]

    def test_without_resume_only_the_flags_given_are_listed(self):
        paths = resumed_input_paths(
            _args(corpus_path="given"), ("corpus_path", "run_dir"), _never_loaded,
        )

        assert paths == ["given"]

    def test_a_checkpoint_that_cannot_be_read_lists_the_flags_alone(self):
        def load(_path: Path):
            raise FileNotFoundError("gone")

        assert resumed_input_paths(_args(resume="x.pt", run_dir="r"), ("run_dir",), load) == ["r"]
