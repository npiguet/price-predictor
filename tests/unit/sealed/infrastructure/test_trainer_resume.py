"""Unit tests for resuming a trainer: the value each resumable flag takes, the
recorded config it is read from, and the refusals, in their order."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sealed.infrastructure.trainer_resume import ResumableFlags, ResumeRefused, recorded_config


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


@dataclass
class _TrainerConfig:
    corpus_path: Path
    checkpoint_dir: Path
    lr: float = 0.5
    embeddings_path: Path | None = None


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


def _never_loaded(_path: Path):
    raise AssertionError("no checkpoint is read without --resume")


def _flags(load=_never_loaded) -> ResumableFlags:
    """``_Config``'s resumable flags, their checkpoint read by ``load``."""
    return ResumableFlags(
        ("corpus_path", "run_dir", "embeddings_path", "lr", "validation_fraction"),
        paths=frozenset({"corpus_path", "run_dir", "embeddings_path"}),
        required_paths=("corpus_path", "run_dir"),
        required_entries=("lr",),
        load=load,
    )


def _resuming(training_config: dict[str, Any] = _RECORDED) -> ResumableFlags:
    """The flags of a trainer whose checkpoint recorded ``training_config``."""
    return _flags(lambda _path: SimpleNamespace(training_config=training_config, name="loaded"))


def _failing(error: Exception) -> ResumableFlags:
    """The flags of a trainer whose loader raises ``error``."""
    def load(_path: Path):
        raise error

    return _flags(load)


class TestTheValueAFlagTakes:
    def test_a_fresh_run_takes_the_flags_given_then_the_config_defaults(self):
        resumed = _flags().resolve(_args(corpus_path="c", run_dir="r", lr=0.75), _Config)

        assert resumed.values == {
            "corpus_path": Path("c"), "run_dir": Path("r"), "embeddings_path": None,
            "lr": 0.75, "validation_fraction": 0.1,
        }
        assert resumed.checkpoint is None
        assert resumed.recorded("agents") is None

    def test_a_resumed_run_takes_what_its_checkpoint_recorded(self):
        resumed = _resuming().resolve(_args(resume="rec/run/latest.pt"), _Config)

        assert resumed.values == {
            "corpus_path": Path("rec/corpus"), "run_dir": Path("rec/run"),
            "embeddings_path": None, "lr": 0.25, "validation_fraction": 0.2,
        }
        assert resumed.checkpoint.name == "loaded"
        assert resumed.recorded("agents") == ("a", "b")
        assert resumed.recorded("never_recorded") is None

    def test_a_flag_given_wins_over_the_recorded_value(self):
        resumed = _resuming().resolve(
            _args(resume="x.pt", lr=0.75, embeddings_path="emb"), _Config,
        )

        assert resumed.values["lr"] == 0.75
        assert resumed.values["embeddings_path"] == Path("emb")
        assert resumed.values["corpus_path"] == Path("rec/corpus")

    def test_a_value_recorded_as_none_falls_back_to_the_config_default(self):
        recorded = {**_RECORDED, "validation_fraction": None}

        resumed = _resuming(recorded).resolve(_args(resume="x.pt"), _Config)

        assert resumed.values["validation_fraction"] == 0.1

    def test_the_values_build_the_config(self):
        resumed = _resuming().resolve(_args(resume="x.pt"), _Config)

        assert _Config(**resumed.values).run_dir == Path("rec/run")


class TestRefusals:
    def test_a_fresh_run_without_a_required_path_names_every_missing_flag(self):
        with pytest.raises(ResumeRefused) as refused:
            _flags().resolve(_args(embeddings_path="emb"), _Config)

        assert str(refused.value) == (
            "--corpus-path, --run-dir required (a resumed run inherits them from "
            "its checkpoint)."
        )

    def test_a_resumed_run_is_refused_only_the_paths_it_did_not_record(self):
        recorded = {**_RECORDED, "corpus_path": None}

        with pytest.raises(ResumeRefused, match=r"^--corpus-path required"):
            _resuming(recorded).resolve(_args(resume="x.pt"), _Config)

        given = _resuming(recorded).resolve(_args(resume="x.pt", corpus_path="c"), _Config)
        assert given.values["corpus_path"] == Path("c")

    def test_a_missing_checkpoint_is_refused_with_the_loader_s_message(self):
        flags = _failing(FileNotFoundError("no checkpoint at gone.pt"))

        with pytest.raises(ResumeRefused) as refused:
            flags.resolve(_args(resume="gone.pt"), _Config)

        assert str(refused.value) == "no checkpoint at gone.pt"

    @pytest.mark.parametrize("entry", ["validation_fraction", "card_embeddings_path", "lr"])
    def test_a_recorded_config_without_an_entry_a_resumed_run_reads_is_refused(self, entry):
        recorded = {key: value for key, value in _RECORDED.items() if key != entry}

        with pytest.raises(ResumeRefused) as refused:
            _resuming(recorded).resolve(_args(resume="x.pt"), _Config)

        assert str(refused.value) == (
            f"Checkpoint x.pt has no '{entry}' entry. Train again instead of resuming it."
        )

    def test_a_missing_entry_is_refused_before_a_missing_path(self):
        recorded = {
            key: value for key, value in _RECORDED.items()
            if key not in ("validation_fraction", "corpus_path")
        }

        with pytest.raises(ResumeRefused, match="'validation_fraction'"):
            _resuming(recorded).resolve(_args(resume="x.pt"), _Config)

    def test_another_failure_of_the_loader_is_not_a_refusal(self):
        with pytest.raises(RuntimeError, match="corrupt"):
            _failing(RuntimeError("corrupt")).resolve(_args(resume="x.pt"), _Config)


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

        resumed = _resuming(recorded).resolve(_args(resume="r/latest.pt"), _Config)

        assert _Config(**resumed.values) == config


#: The flags of a trainer whose run directory is its ``checkpoint_dir``.
_TRAINER = {
    "names": ("corpus_path", "checkpoint_dir", "lr", "embeddings_path"),
    "paths": frozenset({"corpus_path", "checkpoint_dir", "embeddings_path", "unlisted_path"}),
    "required_paths": ("corpus_path", "checkpoint_dir"),
}

_TRAINER_RECORDED = {
    "corpus_path": "rec/corpus", "checkpoint_dir": "rec/run", "embeddings_path": "rec/emb",
    "lr": 0.25, "unlisted_path": "rec/unlisted",
    "validation_fraction": 0.2, "card_embeddings_path": None,
}


def _trainer(load=_never_loaded) -> ResumableFlags:
    return ResumableFlags(**_TRAINER, load=load)


def _resumed_trainer() -> ResumableFlags:
    return _trainer(lambda _path: SimpleNamespace(training_config=_TRAINER_RECORDED))


def _unreadable(_path: Path):
    raise FileNotFoundError("gone")


class TestInputPaths:
    """What a run reads, for its manifest: its path flags but the checkpoint
    directory, in the flags' order."""

    def test_a_flag_given_wins_and_the_rest_come_from_the_resumed_checkpoint(self):
        args = Namespace(resume="x.pt", corpus_path="given", embeddings_path=None)

        assert _resumed_trainer().input_paths(args) == ["given", "rec/emb"]

    def test_neither_the_checkpoint_directory_nor_a_setting_is_an_input(self):
        args = Namespace(resume=None, corpus_path="c", checkpoint_dir="run", lr=0.5,
                         embeddings_path="emb")

        assert _trainer().input_paths(args) == ["c", "emb"]

    def test_without_resume_only_the_flags_given_are_listed(self):
        args = Namespace(resume=None, corpus_path="given", embeddings_path=None)

        assert _trainer().input_paths(args) == ["given"]

    def test_a_checkpoint_that_cannot_be_read_lists_the_flags_alone(self):
        args = Namespace(resume="x.pt", corpus_path=None, embeddings_path="emb")

        assert _trainer(_unreadable).input_paths(args) == ["emb"]


class TestCheckpointDir:
    """Where a run writes, for its manifest, as ``resolve`` resolves it."""

    def test_the_flag_given_wins_over_the_recorded_directory(self):
        args = Namespace(resume="x.pt", checkpoint_dir="given")

        assert _resumed_trainer().checkpoint_dir(args) == Path("given")

    def test_a_resumed_run_writes_where_its_checkpoint_recorded(self):
        args = Namespace(resume="elsewhere/latest.pt", checkpoint_dir=None)
        resolved = _resumed_trainer().resolve(
            Namespace(**{**dict.fromkeys(_TRAINER["names"]), "resume": "elsewhere/latest.pt"}),
            _TrainerConfig,
        )

        assert _resumed_trainer().checkpoint_dir(args) == Path("rec/run")
        assert resolved.values["checkpoint_dir"] == Path("rec/run")

    @pytest.mark.parametrize("flags, resume", [
        (_trainer(), None),
        (_trainer(_unreadable), "x.pt"),
    ])
    def test_a_run_naming_no_directory_has_none(self, flags, resume):
        assert flags.checkpoint_dir(Namespace(resume=resume, checkpoint_dir=None)) is None
