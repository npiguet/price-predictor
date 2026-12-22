"""Unit tests for the Java subprocess a ``WorkerLaunch`` starts."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from sealed.infrastructure.forge_workers import WorkerDecks, WorkerLaunch

RUN_ID = "a3f4b8c2-1234-4abc-9def-0123456789ab"
BEST_OF = 3

#: The Forge classpath a worker's command carries.
CLASSPATH = "price_predictor.infrastructure.forge_classpath.build_forge_classpath"


@pytest.fixture
def stub_classpath():
    """Stub the Forge classpath the worker's command carries."""
    with patch(CLASSPATH, return_value="fake-classpath"):
        yield


def _launch(tmp_path, **fields) -> WorkerLaunch:
    """A launch with an output file, ``fields`` replacing its defaults."""
    return WorkerLaunch(**{
        "output_file": tmp_path / "outcomes.txt", "run_id": RUN_ID, "best_of": BEST_OF, **fields,
    })


def _records_only(tmp_path, **fields) -> WorkerLaunch:
    """A launch with effect records and no output file."""
    return _launch(tmp_path, output_file=None, records_dir=tmp_path / "records", **fields)


def _popen_call(launch: WorkerLaunch, **start):
    """The ``subprocess.Popen`` call ``launch`` starts its worker with."""
    with patch("subprocess.Popen", return_value=MagicMock()) as popen:
        launch.start(**start)
    return popen.call_args


def _command(launch: WorkerLaunch) -> list[str]:
    """The command line ``launch`` starts its worker with."""
    return _popen_call(launch).args[0]


def _has_property(cmd: list[str], prefix: str) -> bool:
    """Whether ``cmd`` carries a ``-D`` property starting with ``prefix``."""
    return any(arg.startswith(f"-D{prefix}") for arg in cmd)


def _started_properties(launch: WorkerLaunch) -> dict[str, str]:
    """The JVM system properties ``launch`` starts its worker with."""
    with patch(
        "price_predictor.infrastructure.jvm_processes.build_jvm_command",
        return_value=["java"],
    ) as build, patch(CLASSPATH, return_value="cp"), patch("subprocess.Popen"):
        launch.start()

    return build.call_args.kwargs["options"].system_properties


@pytest.mark.usefixtures("stub_classpath")
class TestTheCommand:
    def test_command_includes_xmx_flag(self, tmp_path):
        assert "-Xmx1200m" in _command(_launch(tmp_path))

    def test_command_includes_main_class(self, tmp_path):
        assert "com.pricepredictor.connector.MatchWorkerMain" in _command(_launch(tmp_path))

    def test_command_includes_classpath_flag(self, tmp_path):
        cmd = _command(_launch(tmp_path))

        assert cmd[cmd.index("-cp") + 1] == "fake-classpath"

    def test_output_file_passed_as_system_property(self, tmp_path):
        output_file = tmp_path / "sealed" / "match-outcomes.txt"

        assert f"-Doutput.file={output_file}" in _command(
            _launch(tmp_path, output_file=output_file))

    def test_start_returns_popen_handle(self, tmp_path):
        mock_proc = MagicMock()
        with patch("subprocess.Popen", return_value=mock_proc):
            result = _launch(tmp_path).start()

        assert result is mock_proc

    def test_log_file_used_when_provided(self, tmp_path):
        log_file = MagicMock()

        kwargs = _popen_call(_launch(tmp_path), log_file=log_file).kwargs

        assert kwargs["stdout"] is log_file
        assert kwargs["stderr"] is log_file


@pytest.mark.usefixtures("stub_classpath")
class TestSideDecks:
    """``WorkerDecks``' ``side_a`` / ``side_b`` / ``side_b_weight``
    propagate to the Java worker as ``-Dside.a.decks.file`` /
    ``-Dside.b.decks.file`` / ``-Dside.b.decks.weight`` system properties."""

    def test_side_a_path_added_as_system_property(self, tmp_path):
        side_a = tmp_path / "side-a.txt"

        cmd = _command(_launch(tmp_path, decks=WorkerDecks(side_a=side_a)))

        assert f"-Dside.a.decks.file={side_a}" in cmd
        assert not _has_property(cmd, "side.b.decks.file=")
        # Without --side-b-decks the weight property is also omitted.
        assert not _has_property(cmd, "side.b.decks.weight=")

    def test_side_b_path_and_weight_added_as_system_properties(self, tmp_path):
        side_b = tmp_path / "side-b.txt"

        cmd = _command(_launch(tmp_path, decks=WorkerDecks(side_b=side_b, side_b_weight=8)))

        assert f"-Dside.b.decks.file={side_b}" in cmd
        assert "-Dside.b.decks.weight=8" in cmd

    def test_side_paths_omitted_when_none(self, tmp_path):
        assert not _has_property(_command(_launch(tmp_path)), "side.")


@pytest.mark.usefixtures("stub_classpath")
class TestDecksOnly:
    """``decks_only`` forces both sides onto the decks file, as
    ``-Dsealed.decks.only``. A coverage or altered-card deck belongs to no set, so
    the Forge-method branch would resolve its sentinel set code against
    Forge's booster/edition tables and throw; this flag exists to prevent the
    roll from ever reaching that branch."""

    def test_decks_only_true_passed_as_system_property(self, tmp_path):
        cmd = _command(_launch(tmp_path, decks=WorkerDecks(decks_only=True)))

        assert "-Dsealed.decks.only=true" in cmd

    def test_decks_only_omitted_by_default(self, tmp_path):
        assert not _has_property(_command(_launch(tmp_path)), "sealed.decks.only=")


@pytest.mark.usefixtures("stub_classpath")
class TestProgressFile:
    """``progress_file`` reaches the worker as ``-Dsealed.progress.file``,
    independent of ``output_file``.

    A records-only round appends to no sealed corpus, so its progress tally
    needs a channel of its own: a caller can request a progress tally without
    also passing a real ``output_file`` (which would flip records-only mode
    off and construct a real sealed corpus (``SealedCorpus``), see
    ``MatchWorkerMain.java``'s ``recordsOnly()``)."""

    def test_progress_file_passed_as_system_property(self, tmp_path):
        progress = tmp_path / "run-id.progress.txt"

        cmd = _command(_launch(tmp_path, progress_file=progress))

        assert f"-Dsealed.progress.file={progress}" in cmd

    def test_progress_file_omitted_by_default(self, tmp_path):
        assert not _has_property(_command(_launch(tmp_path)), "sealed.progress.file=")

    def test_progress_file_works_with_output_file_absent(self, tmp_path):
        # The exact records-only shape CollectorSupervisor.start_worker uses:
        # no output file, a records directory, a progress file. Must not
        # raise the "needs an output file, effect records, or both"
        # ValueError, and must still emit the progress property.
        progress = tmp_path / "run-id.progress.txt"

        cmd = _command(_records_only(tmp_path, progress_file=progress))

        assert f"-Dsealed.progress.file={progress}" in cmd
        assert not _has_property(cmd, "output.file=")


@pytest.mark.usefixtures("stub_classpath")
class TestRunIdAndBestOf:
    """Both are required and reach the worker as system properties;
    ``best_of`` is a positive odd integer."""

    def test_run_id_passed_as_system_property(self, tmp_path):
        assert f"-Dmatch.run.id={RUN_ID}" in _command(_launch(tmp_path))

    def test_best_of_passed_as_system_property(self, tmp_path):
        assert "-Dmatch.best.of=7" in _command(_launch(tmp_path, best_of=7))

    @pytest.mark.parametrize("best_of", [4, 0, -3])
    def test_a_best_of_that_is_not_positive_and_odd_raises(self, tmp_path, best_of):
        with pytest.raises(ValueError, match="positive odd integer"):
            _launch(tmp_path, best_of=best_of).start()

    def test_a_launch_recording_nothing_raises(self, tmp_path):
        with pytest.raises(ValueError, match="record nothing"):
            _launch(tmp_path, output_file=None).start()


@pytest.mark.usefixtures("stub_classpath")
class TestEffectRecords:
    """``records_dir`` / ``worker_index`` reach the worker, and the
    per-JVM half of a record id deliberately does not.

    The pool restarts a worker slot hundreds of times per run, so anything this
    launcher passes is by definition the same for every lifetime of that slot.
    That is why the shard writer mints its own lifetime token: a token handed
    down from here would be constant across restarts and would reissue the
    previous JVM's record and game ids, which is exactly what the first
    collected corpus did.
    """

    def test_records_dir_and_worker_index_passed_as_system_properties(self, tmp_path):
        records = tmp_path / "effects" / "records"

        cmd = _command(_launch(tmp_path, records_dir=records, worker_index=3))

        assert f"-Deffect.records.dir={records}" in cmd
        assert "-Deffect.worker.index=3" in cmd

    def test_allowing_a_degraded_engine_is_a_property_only_when_asked_for(self, tmp_path):
        default = _command(_records_only(tmp_path))
        allowed = _command(_records_only(tmp_path, allow_degraded=True))

        assert not _has_property(default, "worker.allow.degraded")
        assert "-Dworker.allow.degraded=true" in allowed

    def test_the_lifetime_token_is_never_supplied_by_the_launcher(self, tmp_path):
        # The worker mints its own lifetime token. A launcher passing one
        # would pin one value for every restart of the slot, which is the
        # defect the token was added to fix.
        cmd = _command(_records_only(tmp_path, worker_index=0))

        assert not _has_property(cmd, "effect.worker.lifetime")

    def test_a_respawned_slot_is_launched_identically(self, tmp_path):
        # Two lifetimes of one slot, from the supervisor's point of view. Nothing
        # here tells them apart, so nothing the worker counts from zero may be
        # namespaced by what this command line carries.
        first = _command(_records_only(tmp_path, worker_index=2))
        second = _command(_records_only(tmp_path, worker_index=2))

        assert first == second

    def test_the_random_player_caps_reach_the_command_line(self, tmp_path):
        """The random-player knobs ride the caps to the worker (FR-021)."""
        from sealed.domain.collection_settings import CollectionCaps

        caps = CollectionCaps(random_player_share=0.125, random_player_probability=0.25)

        cmd = _command(_launch(tmp_path, records_dir=tmp_path / "records", collection_caps=caps))

        assert "-Deffect.random.player.share=0.125" in cmd
        assert "-Deffect.random.player.probability=0.25" in cmd


@pytest.mark.usefixtures("stub_classpath")
class TestTheStopProtocol:
    """The worker reads its stop file and recycle time from two properties
    (``WorkerStop``), pinned to the Java names by
    ``tests/unit/infrastructure/test_worker_stop_protocol.py``.

    One given a stop file has a process group of its own: the console's
    Ctrl-C must reach the supervisor alone, which asks each worker to stop at
    its game's end; a worker in the console's group would close its shard at
    once, its game cut (FR-058i)."""

    def test_both_properties_reach_the_command(self, tmp_path):
        stop = tmp_path / "logs" / "run.0.stop"

        cmd = _command(_records_only(tmp_path, stop_file=stop, recycle_seconds=600))

        assert f"-Dworker.stop.file={stop}" in cmd
        assert "-Dworker.recycle.seconds=600" in cmd

    def test_neither_by_default(self, tmp_path):
        assert not _has_property(_command(_launch(tmp_path)), "worker.")

    def test_a_worker_given_a_stop_file_starts_in_a_new_process_group(self, tmp_path):
        import os
        import subprocess

        options = _popen_call(
            _records_only(tmp_path, stop_file=tmp_path / "run.0.stop", recycle_seconds=600),
        ).kwargs

        if os.name == "nt":
            assert options["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            assert options["start_new_session"] is True

    def test_one_without_keeps_the_console_s_group(self, tmp_path):
        options = _popen_call(_launch(tmp_path)).kwargs

        assert "creationflags" not in options
        assert options["start_new_session"] is True


class TestEveryPropertyTheWorkerReadsIsOneTheLauncherWrites:
    """The worker's own property names (``MatchWorkerMain``, ``HoldoutCards``,
    ``WorkerStop``) beside the caps (pinned in ``test_collection_caps.py``):
    a launch with every option set writes each of them, and nothing else."""

    @staticmethod
    def _java_properties() -> set[str]:
        import re

        from tests.unit.forge_sources import connector_source

        found: set[str] = set()
        for source in ("MatchWorkerMain.java", "HoldoutCards.java", "WorkerStop.java"):
            found |= set(re.findall(r'static final String [A-Z_]+ = "([a-z]+(?:\.[a-z]+)+)";',
                                    connector_source(source)))
        return found

    def test_a_full_launch_writes_exactly_the_worker_s_properties(self, tmp_path, stub_classpath):
        cmd = _command(_launch(
            tmp_path,
            decks=WorkerDecks(
                side_a=tmp_path / "a.txt",
                side_b=tmp_path / "b.txt",
                side_b_weight=6,
                exclude_cards=tmp_path / "holdout.txt",
                decks_only=True,
            ),
            progress_file=tmp_path / "progress.txt",
            records_dir=tmp_path / "records",
            worker_index=4,
            altered_card_scripts=tmp_path / "altered-cards",
            allow_degraded=True,
            stop_file=tmp_path / "w.stop",
            recycle_seconds=600,
        ))
        written = {arg[2:].split("=", 1)[0] for arg in cmd if arg.startswith("-D")}

        java = self._java_properties()
        assert {"output.file", "sealed.exclude.cards", "effect.altered.card.scripts",
                "worker.stop.file", "worker.recycle.seconds"} <= java
        assert written == java
        assert f"-Dsealed.exclude.cards={tmp_path / 'holdout.txt'}" in cmd
        assert f"-Deffect.altered.card.scripts={tmp_path / 'altered-cards'}" in cmd


class TestDepletedCollection:
    """`match-outcomes --exclude-cards` reaches the worker.

    `generate-pools --exclude-cards` does not cover the collection path:
    `MatchGenerator` opens its own pool per match rather than reading a pools
    file, so without this flag a "depleted" collection run quietly plays
    full-strength pools and every game it writes holds excluded cards.
    """

    def test_the_exclusion_reaches_the_match_worker(self, tmp_path):
        listed = tmp_path / "holdout-cards.txt"

        props = _started_properties(
            _launch(tmp_path, best_of=7, decks=WorkerDecks(exclude_cards=listed)))

        assert props["sealed.exclude.cards"] == str(listed)

    def test_an_ordinary_run_sets_no_exclusion_property(self, tmp_path):
        props = _started_properties(_launch(tmp_path, best_of=7))

        assert "sealed.exclude.cards" not in props
