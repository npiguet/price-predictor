"""Where the draft commands write and read under ``output/`` and ``models/``:
each path has a flag, and none has a default (025 LAYOUT-2)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from draft.infrastructure import cli
from draft.infrastructure.cli import build_parser
from tests.unit.draft.trainer_configs import recorded, trainer_config

_RUN = "models/draft/gen3/agent/2026-11-15-online"
_CACHE = "output/draft/gen3/cache/2026-11-15-encoder"
_LOGS = "output/draft/gen3/records/2026-11-15-x/logs"
#: What the offline trainers need on a fresh run (none of these has a default).
_FRESH = ["--drafts-path", "d.jsonl", "--cards-path", "cards"]


def _args(*argv: str):
    return build_parser().parse_args(list(argv))


def _rl(*extra: str) -> list[str]:
    """A fresh ``train-draft-agent-rl`` command line with ``extra`` flags."""
    return ["train-draft-agent-rl", "--checkpoint", "ref.pt", "--learner-agents", "gen-2",
            "--rollout-temperature", "1.0", *_FRESH, *extra]


#: What a resumed RL run needs recorded beyond the paths.
_RL_RECORDED = {"learner_agents": ["gen-2"], "rollout_temperature": 1.0}


# --------------------------------------------------------------------------- #
# The offline trainers' checkpoint directory
# --------------------------------------------------------------------------- #

class TestTheOfflineTrainersCheckpointDirectory:
    def test_train_draft_agent_writes_where_the_flag_says(self, monkeypatch):
        config = trainer_config(
            monkeypatch, ["train-draft-agent", *_FRESH, "--checkpoint-dir", _RUN])
        assert config.checkpoint_dir == Path(_RUN)

    def test_train_draft_agent_rl_writes_where_the_flag_says(self, monkeypatch):
        assert trainer_config(
            monkeypatch, _rl("--checkpoint-dir", _RUN)).checkpoint_dir == Path(_RUN)

    @pytest.mark.parametrize("command", ["train-draft-agent", "train-draft-agent-rl"])
    def test_a_resumed_run_keeps_the_directory_it_ran_in(self, monkeypatch, command):
        resumed = recorded(checkpoint_dir=_RUN, **_RL_RECORDED)
        config = trainer_config(
            monkeypatch, [command, "--resume", f"{_RUN}/latest.pt"], resumed)
        assert config.checkpoint_dir == Path(_RUN)

    @pytest.mark.parametrize("command", ["train-draft-agent", "train-draft-agent-rl"])
    def test_the_manifest_is_kept_in_that_directory(self, command):
        args = _args(command, "--checkpoint-dir", _RUN)
        assert cli.RUN_MANIFESTS[command].run_dir(args) == Path(_RUN)

    @pytest.mark.parametrize("command", ["train-draft-agent", "train-draft-agent-rl"])
    def test_unset_no_manifest_is_kept_and_the_trainer_refuses(self, command):
        assert cli.RUN_MANIFESTS[command].run_dir(_args(command)) is None

    def test_a_resume_s_manifest_follows_the_directory_the_run_writes(self, tmp_path, monkeypatch):
        """The resumed checkpoint's recorded directory, as the trainer resolves it."""
        from draft.infrastructure.draft_agent_store import DraftAgentStore

        class _Loaded:
            training_config = {"checkpoint_dir": _RUN}

        monkeypatch.setattr(DraftAgentStore, "load_checkpoint", lambda _self, _path: _Loaded())
        args = _args("train-draft-agent", "--resume", str(tmp_path / "elsewhere.pt"))
        assert cli.RUN_MANIFESTS["train-draft-agent"].run_dir(args) == Path(_RUN)

    def test_a_resume_lists_the_input_paths_its_checkpoint_recorded(self, tmp_path, monkeypatch):
        from draft.infrastructure.draft_agent_store import DraftAgentStore

        class _Loaded:
            training_config = {"drafts_path": "d.jsonl", "cards_path": "cards", "lr": 1e-4}

        monkeypatch.setattr(DraftAgentStore, "load_checkpoint", lambda _self, _path: _Loaded())
        args = _args("train-draft-agent", "--resume", str(tmp_path / "r.pt"),
                     "--cards-path", "given-cards")
        inputs = cli.RUN_MANIFESTS["train-draft-agent"].input_paths(args)
        assert Path("d.jsonl") in inputs, "inherited from the checkpoint"
        assert Path("given-cards") in inputs and Path("cards") not in inputs, "a flag wins"

    def test_a_resume_of_a_run_that_recorded_none_keeps_no_manifest(self, tmp_path, monkeypatch):
        from draft.infrastructure.draft_agent_store import DraftAgentStore

        class _Loaded:
            training_config = {"lr": 1e-4}

        monkeypatch.setattr(DraftAgentStore, "load_checkpoint", lambda _self, _path: _Loaded())
        args = _args("train-draft-agent-rl", "--resume", str(tmp_path / "old.pt"))
        assert cli.RUN_MANIFESTS["train-draft-agent-rl"].run_dir(args) is None


# --------------------------------------------------------------------------- #
# The online trainer's run directory
# --------------------------------------------------------------------------- #

def _online(*extra: str):
    return _args("train-draft-agent-online", "--learner", "gen-3=a.pt", "--frozen", "gen-1=b.pt",
                 "--scorer-checkpoint", "s.pt", "--cards-path", "cards",
                 "--output-path", "d.jsonl", "--agent-temp", "gen-3=2.0", *extra)


class TestTheOnlineTrainersRunDirectory:
    def _config(self, monkeypatch, *extra):
        import draft.application.train_draft_agent.online as interface
        import draft.application.train_draft_agent.online._run as online

        seen = []
        monkeypatch.setattr(interface, "validate_config", lambda _config: None)
        monkeypatch.setattr(online.TrainDraftAgentOnlineUseCase, "execute",
                            lambda _self, config: seen.append(config) or 0)
        args = _online(*extra)
        assert args.func(args) == 0
        return seen[0]

    def test_checkpoints_and_worker_logs_go_to_the_flag_s_directory(self, monkeypatch):
        config = self._config(monkeypatch, "--checkpoint-dir", _RUN)
        assert config.checkpoint_dir == Path(_RUN)
        assert config.worker_log_dir == Path(_RUN) / "logs"

    def test_the_manifest_is_kept_in_the_run_directory(self):
        args = _online("--checkpoint-dir", _RUN)
        assert cli.RUN_MANIFESTS["train-draft-agent-online"].run_dir(args) == Path(_RUN)

    def test_the_generation_it_drives_logs_its_workers_there(self):
        from draft.application.train_draft_agent.online import (
            TrainDraftAgentOnlineConfig,
            TrainDraftAgentOnlineUseCase,
        )

        config = TrainDraftAgentOnlineConfig(
            learner_label="gen-3", scorer_checkpoint=Path("s.pt"), cards_path=Path("cards"),
            output_path=Path("d.jsonl"), checkpoint_dir=Path(_RUN),
            worker_log_dir=Path(_RUN) / "logs", card_embeddings_path=Path(_CACHE),
        )
        generation = TrainDraftAgentOnlineUseCase._generation_config(config, 2.0)
        assert generation.worker_log_dir == Path(_RUN) / "logs"
        assert generation.card_embeddings_path == Path(_CACHE)

    def test_its_checkpoints_are_written_in_the_config_s_directory(self, tmp_path):
        """``_snapshot`` and ``_write_best`` name files in ``checkpoint_dir``."""
        import draft.application.train_draft_agent.online._run as online
        from draft.application.train_draft_agent.online._checkpoints import (
            CheckpointSource,
            CheckpointStamp,
        )

        written = []
        config = online.TrainDraftAgentOnlineConfig(
            scorer_checkpoint=Path("s.pt"), cards_path=Path("cards"),
            output_path=Path("d.jsonl"), checkpoint_dir=tmp_path / "run",
            worker_log_dir=tmp_path / "run" / "logs",
        )
        source = CheckpointSource(
            store=None, model=None, optimizer=None, config=config,
            starting_checkpoint=None, generation=0,
        )
        stamp = CheckpointStamp(rounds=1)
        original = online._write_checkpoint
        try:
            online._write_checkpoint = lambda _source, _stamp, path: written.append(path)
            online.TrainDraftAgentOnlineUseCase._snapshot(source, stamp)
            online.TrainDraftAgentOnlineUseCase._write_best(
                source, stamp, round_index=0, margin=None)
        finally:
            online._write_checkpoint = original
        assert [path.parent for path in written] == [tmp_path / "run"] * 2
        assert written[1].name.startswith("best_")


# --------------------------------------------------------------------------- #
# generate-draft-data's worker logs
# --------------------------------------------------------------------------- #

class TestGenerateDraftDataWorkerLogs:
    def _config(self, monkeypatch, *extra):
        from draft.application import generate_draft_data

        seen = []
        monkeypatch.setattr(generate_draft_data.GenerateDraftDataSupervisor, "run",
                            lambda self: seen.append(self._config) or 0)
        args = _args("generate-draft-data", "--n-drafts", "1", "--scorer-checkpoint", "s.pt",
                     "--picker-checkpoint", "p.pt", "--cards-path", "cards",
                     "--output-path", "d.jsonl", "--logs-dir", _LOGS, *extra)
        assert args.func(args) == 0
        return seen[0]

    def test_they_go_to_the_flag_s_directory(self, monkeypatch):
        assert self._config(monkeypatch).worker_log_dir == Path(_LOGS)

    def test_the_worker_is_started_with_that_directory(self, tmp_path, monkeypatch):
        from draft.application.generate_draft_data import (
            GenerateDraftDataConfig,
            GenerateDraftDataSupervisor,
        )
        from draft.infrastructure.draft_worker_connector import DraftWorkerConnector

        started = []
        monkeypatch.setattr(DraftWorkerConnector, "start",
                            lambda _self, launch: started.append(launch))
        config = GenerateDraftDataConfig(
            n_drafts=1, agent_mix=[("draft-agent", 1)], scorer_checkpoint=Path("s.pt"),
            cards_path=Path("cards"), output_path=tmp_path / "d.jsonl",
            worker_log_dir=tmp_path / "logs")
        GenerateDraftDataSupervisor(config)._default_launch_worker(frozenset({"draft-agent"}))()
        assert started[0].log_dir == tmp_path / "logs"


# --------------------------------------------------------------------------- #
# --card-embeddings-path on every reader of stored card embeddings
# --------------------------------------------------------------------------- #

class TestEmbeddingsPath:
    def test_the_offline_trainers_read_them_where_the_flag_says(self, monkeypatch):
        assert trainer_config(monkeypatch, [
            "train-draft-agent", *_FRESH, "--checkpoint-dir", _RUN,
            "--card-embeddings-path", _CACHE,
        ]).card_embeddings_path == Path(_CACHE)
        assert trainer_config(
            monkeypatch, _rl("--checkpoint-dir", _RUN, "--card-embeddings-path", _CACHE),
        ).card_embeddings_path == Path(_CACHE)

    def test_a_resumed_offline_trainer_keeps_them(self, monkeypatch):
        assert trainer_config(
            monkeypatch, ["train-draft-agent", "--resume", "x.pt"],
            recorded(card_embeddings_path=_CACHE),
        ).card_embeddings_path == Path(_CACHE)

    def test_unset_they_are_read_beside_the_cards(self, monkeypatch):
        fresh = ["train-draft-agent", *_FRESH, "--checkpoint-dir", _RUN]
        assert trainer_config(monkeypatch, fresh).card_embeddings_path is None
        assert trainer_config(
            monkeypatch, _rl("--checkpoint-dir", _RUN)).card_embeddings_path is None

    def test_generate_draft_data_reads_them_where_the_flag_says(self, monkeypatch):
        config = TestGenerateDraftDataWorkerLogs()._config(
            monkeypatch, "--card-embeddings-path", _CACHE)
        assert config.card_embeddings_path == Path(_CACHE)

    def test_the_online_trainer_reads_them_where_the_flag_says(self, monkeypatch):
        config = TestTheOnlineTrainersRunDirectory()._config(
            monkeypatch, "--checkpoint-dir", _RUN, "--card-embeddings-path", _CACHE)
        assert config.card_embeddings_path == Path(_CACHE)

    def test_validate_builder_reads_them_where_the_flag_says(self, monkeypatch):
        from draft.application import validate_builder

        seen = []
        monkeypatch.setattr(validate_builder, "run_validate", lambda config: seen.append(config))
        monkeypatch.setattr(validate_builder, "format_diagnostic", lambda _diagnostic: "")
        args = _args("validate-builder", "--pools-from", "d.jsonl", "--scorer-checkpoint", "s.pt",
                     "--picker-checkpoint", "p.pt", "--cards-path", "cards",
                     "--card-embeddings-path", _CACHE)
        assert args.func(args) == 0
        assert seen[0].card_embeddings_path == Path(_CACHE)

    def test_the_online_width_probe_reads_the_embeddings_tree(self, tmp_path):
        import numpy as np

        from draft.application.train_draft_agent.online._config_validation import (
            check_embedding_width,
        )

        (tmp_path / "cache" / "a").mkdir(parents=True)
        np.savez(tmp_path / "cache" / "a" / "c.npz", embedding=np.zeros(6, dtype=np.float32))
        config = SimpleNamespace(cards_path=tmp_path / "cards",
                                 card_embeddings_path=tmp_path / "cache")
        assert check_embedding_width(SimpleNamespace(embedding_dim=6), config) == 6
        with pytest.raises(ValueError, match=r"under .*cache are 6-wide"):
            check_embedding_width(SimpleNamespace(embedding_dim=8), config)

    @pytest.mark.parametrize("argv", [
        ["generate-draft-data", "--n-drafts", "1", "--scorer-checkpoint", "s.pt",
         "--picker-checkpoint", "p.pt", "--cards-path", "cards", "--output-path", "o/d.jsonl",
         "--logs-dir", _LOGS],
        ["train-draft-agent", *_FRESH, "--checkpoint-dir", _RUN],
        ["train-draft-agent-online", "--learner", "gen-3=a.pt", "--scorer-checkpoint", "s.pt",
         "--cards-path", "cards", "--output-path", "o/d.jsonl", "--checkpoint-dir", _RUN],
    ])
    def test_every_writer_lists_the_embeddings_it_read(self, argv):
        args = _args(*argv, "--card-embeddings-path", _CACHE)
        assert Path(_CACHE) in cli.RUN_MANIFESTS[argv[0]].input_paths(args)
