"""Unit tests for the shared Forge JVM helpers."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from forge_runner.jvm import _classpath, _custom_cards, _job_objects, _processes
from forge_runner.jvm._classpath import build_forge_classpath, resolve_connector_jar
from forge_runner.jvm._custom_cards import claim_staging as real_claim_staging
from forge_runner.jvm._custom_cards import clear_stale_staging as real_clear_stale_staging
from forge_runner.jvm._processes import (
    UNSAFE_MEMORY_ACCESS_OPTION,
    JvmOptions,
    build_jvm_command,
    parse_java_feature_version,
)

# Bound at import, before the unit-test conftest swaps the module attribute
# for a stub, so the probe itself can still be exercised here.
from forge_runner.jvm._processes import java_feature_version as real_java_feature_version
from forge_runner.jvm._processes import kill_process_tree as real_kill_process_tree
from tests.tree_kill_guard import REAL_KILL_TREE
from tests.unit.forge_runner.real_processes import (
    SLEEPER,
    OwnedProcess,
    end_tree,
    start_with_grandchild,
    wait_for_file,
)


class TestResolveConnectorJar:
    def test_raises_when_jar_missing(self, tmp_path):
        with patch.object(_classpath, "project_root", return_value=tmp_path):
            with pytest.raises(FileNotFoundError, match="mvn install"):
                resolve_connector_jar()

    def test_returns_path_when_jar_exists(self, tmp_path):
        jar_dir = tmp_path / "forge-connector" / "target"
        jar_dir.mkdir(parents=True)
        jar = jar_dir / _classpath.CONNECTOR_JAR_NAME
        jar.write_bytes(b"")
        with patch.object(_classpath, "project_root", return_value=tmp_path):
            assert resolve_connector_jar() == jar


class TestBuildForgeClasspath:
    @pytest.fixture
    def fake_jar(self, tmp_path):
        jar_dir = tmp_path / "forge-connector" / "target"
        jar_dir.mkdir(parents=True)
        (jar_dir / _classpath.CONNECTOR_JAR_NAME).write_bytes(b"")
        with patch.object(_classpath, "project_root", return_value=tmp_path):
            yield tmp_path

    def test_includes_connector_and_core_modules(self, fake_jar):
        cp = build_forge_classpath()
        parts = cp.split(os.pathsep)
        assert any(_classpath.CONNECTOR_JAR_NAME in p for p in parts)
        assert any("forge-game" in p for p in parts)
        assert any("forge-core" in p for p in parts)

    def test_includes_gui_and_ai(self, fake_jar):
        cp = build_forge_classpath()
        assert "forge-gui" in cp
        assert "forge-ai" in cp

    def test_dependency_glob_appended_when_requested(self, fake_jar):
        cp = build_forge_classpath(include_dependency_glob=True)
        assert os.path.join("forge-game", "target", "dependency", "*") in cp

    def test_dependency_glob_omitted_by_default(self, fake_jar):
        cp = build_forge_classpath()
        assert os.path.join("dependency", "*") not in cp


class TestRunForgeWorker:
    @pytest.mark.parametrize("glob", [False, True])
    def test_dependency_glob_reaches_the_classpath(self, tmp_path, glob):
        jar_dir = tmp_path / "forge-connector" / "target"
        jar_dir.mkdir(parents=True)
        (jar_dir / _classpath.CONNECTOR_JAR_NAME).write_bytes(b"")
        with patch.object(_classpath, "project_root", return_value=tmp_path), \
             patch.object(_processes.subprocess, "Popen") as popen:
            popen.return_value.communicate.return_value = (None, None)
            popen.return_value.returncode = 0
            if glob:
                _processes.run_forge_worker(
                    "Main", run=_processes.OneShotRun(include_dependency_glob=True),
                )
            else:
                _processes.run_forge_worker("Main")

        cmd = popen.call_args.args[0]
        classpath = cmd[cmd.index("-cp") + 1]
        assert (os.path.join("dependency", "*") in classpath) is glob


@pytest.mark.usefixtures("stub_classpath")
class TestBuildJvmCommand:
    def test_minimal_command_starts_with_java(self, stub_classpath):
        cmd = build_jvm_command(main_class="com.example.Main")
        assert cmd[0] == "java"
        assert "-cp" in cmd
        cp_index = cmd.index("-cp")
        assert cmd[cp_index + 1] == stub_classpath
        assert cmd[-1] == "com.example.Main"

    def test_xmx_flag_included(self):
        cmd = build_jvm_command(
            main_class="com.example.Main", options=JvmOptions(xmx="1200m")
        )
        assert "-Xmx1200m" in cmd

    def test_system_properties_precede_classpath(self):
        cmd = build_jvm_command(
            main_class="com.example.Main",
            options=JvmOptions(system_properties={"foo": "bar", "best.of": "3"}),
        )
        assert "-Dfoo=bar" in cmd
        assert "-Dbest.of=3" in cmd
        cp_index = cmd.index("-cp")
        for prop in ("-Dfoo=bar", "-Dbest.of=3"):
            assert cmd.index(prop) < cp_index

    def test_main_args_appended_after_main_class(self):
        cmd = build_jvm_command(
            main_class="com.example.Main",
            main_args=["--set", "RVR", "--size", "10"],
        )
        main_index = cmd.index("com.example.Main")
        assert cmd[main_index + 1 :] == ["--set", "RVR", "--size", "10"]


@pytest.mark.usefixtures("stub_classpath")
class TestUnsafeMemoryAccessOption:
    """JDK 24+ warns on every worker's stderr about Guava's Unsafe calls; the
    option silences it, and JDK 17 would refuse to start with it."""

    @pytest.mark.parametrize("version", [24, 25])
    def test_a_jdk_that_warns_gets_the_option_first(self, monkeypatch, version):
        monkeypatch.setattr(_processes, "java_feature_version", lambda: version)
        cmd = build_jvm_command(main_class="com.example.Main")
        assert cmd[:2] == ["java", UNSAFE_MEMORY_ACCESS_OPTION]

    @pytest.mark.parametrize("version", [17, 21, 23, None])
    def test_an_older_or_unidentified_jdk_gets_no_option(self, monkeypatch, version):
        monkeypatch.setattr(_processes, "java_feature_version", lambda: version)
        cmd = build_jvm_command(main_class="com.example.Main")
        assert UNSAFE_MEMORY_ACCESS_OPTION not in cmd

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ('java version "25.0.1" 2025-10-21 LTS', 25),
            ('openjdk version "17.0.12" 2024-07-16', 17),
            ('openjdk version "24" 2025-03-18', 24),
            ('java version "1.8.0_421"', 8),
            ("no version here", None),
        ],
    )
    def test_the_feature_release_is_read_off_java_version(self, output, expected):
        assert parse_java_feature_version(output) == expected

    def test_a_missing_java_answers_none(self):
        with patch("subprocess.run", side_effect=FileNotFoundError("java")):
            assert real_java_feature_version.__wrapped__() is None

    def test_the_probe_reads_what_java_prints_on_stderr(self):
        with patch("subprocess.run") as run:
            run.return_value.stderr = 'openjdk version "21.0.4" 2024-07-16'
            assert real_java_feature_version.__wrapped__() == 21
        assert run.call_args[0][0] == ["java", "-version"]


class TestKillProcessTree:
    """No test kills a real process; a wait that times out is not swallowed,
    so a survivor is not reported dead."""

    @pytest.mark.real_process_kill
    def test_a_real_child_and_its_grandchild_both_die(self, tmp_path):
        child, grandchild = start_with_grandchild(tmp_path / "grandchild.pid")
        try:
            assert _processes.kill_process_tree(child) is True
            assert child.poll() is not None
            assert not grandchild.is_alive(within=10)
        finally:
            child.kill()
            grandchild.end()

    def test_a_process_already_gone_counts_as_killed(self):
        class Exited:
            pid = 7

            def poll(self):
                return 0

        assert real_kill_process_tree(Exited()) is True

    def _stubborn(self, *, dies_on_kill: bool):
        class Stubborn:
            pid = 4242
            killed = False

            def poll(self):
                return 0 if self.killed and dies_on_kill else None

            def wait(self, timeout=None):
                if self.poll() is None:
                    raise subprocess.TimeoutExpired("java", timeout)
                return 0

            def kill(self):
                self.killed = True

        return Stubborn()

    @pytest.fixture
    def taskkill(self, monkeypatch):
        """The real tree kill, for a fake process: what it would run is recorded."""
        run = MagicMock()
        monkeypatch.setattr(_processes.subprocess, "run", run)
        monkeypatch.setattr(_processes.platform, "system", lambda: "Windows")
        monkeypatch.setattr(_processes, "_kill_tree", REAL_KILL_TREE)
        return run

    def test_a_tree_kill_that_times_out_falls_back_to_killing_the_process(self, taskkill):
        proc = self._stubborn(dies_on_kill=True)
        assert real_kill_process_tree(proc, timeout=0.01) is True
        assert taskkill.call_args.args[0][:3] == ["taskkill", "/F", "/T"]
        assert proc.killed

    def test_a_survivor_is_reported_not_swallowed(self, taskkill, capsys):
        proc = self._stubborn(dies_on_kill=False)
        assert real_kill_process_tree(proc, timeout=0.01) is False
        taskkill.assert_called_once()
        assert "PID 4242 survived" in capsys.readouterr().out


@pytest.mark.skipif(os.name != "nt", reason="the job object is Windows-only")
class TestWorkersDieWithTheirParent:
    """A hard-killed supervisor (Stop-Process, taskkill without /T)
    left its JVMs running and appending to shards; a worker bound to the
    parent's job object is killed by Windows when the parent's handle closes."""

    _PARENT = (
        "import subprocess, sys, time, os\n"
        "from forge_runner.jvm import _job_objects\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "bound = _job_objects.bind_to_this_process(child)\n"
        "open(sys.argv[1] + '.tmp', 'w').write(f'{child.pid} {bound}')\n"
        "os.replace(sys.argv[1] + '.tmp', sys.argv[1])\n"
        "time.sleep(60)\n"
    )

    def _start_parent(self, tmp_path):
        out = tmp_path / "child.txt"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(["src", "."]))
        parent = subprocess.Popen(
            [sys.executable, "-c", self._PARENT, str(out)],
            env=env, cwd=_classpath.project_root(),
        )
        try:
            pid, bound = wait_for_file(out, parent).split()
            worker = OwnedProcess(int(pid))
        except BaseException:
            end_tree(parent)
            raise
        return parent, worker, bound == "True"

    def test_a_hard_killed_parent_takes_its_bound_worker_with_it(self, tmp_path):
        parent, worker, bound = self._start_parent(tmp_path)
        try:
            assert bound
            parent.kill()  # TerminateProcess: no finally, no handler runs
            parent.wait(timeout=10)
            assert not worker.is_alive(within=10)
        finally:
            parent.kill()
            worker.end()

    def test_a_process_without_a_handle_is_left_unbound(self):
        """A test's fake process has a made-up PID: binding by PID could put
        an unrelated process in the job."""

        class Fake:
            pid = 1000

        assert _job_objects.bind_to_this_process(Fake()) is False

    def test_a_mock_process_is_left_unbound(self, capsys):
        """A ``MagicMock`` answers ``_handle`` with a made-up value too, which
        could name one of this process's own handles: it is never tried."""
        assert _job_objects.bind_to_this_process(MagicMock(pid=1000)) is False
        assert "Could not bind" not in capsys.readouterr().out


class TestOneShotTimeout:
    """A one-shot JVM runs under a timeout, so a hung Forge startup does not hang
    the command."""

    @pytest.mark.real_process_kill
    def test_a_one_shot_worker_past_its_timeout_is_killed_and_raises(self, monkeypatch):
        started: list[subprocess.Popen] = []
        real_popen = subprocess.Popen

        def popen(*args, **kwargs):
            started.append(real_popen(*args, **kwargs))
            return started[-1]

        monkeypatch.setattr(_processes, "build_jvm_command", lambda **_: list(SLEEPER))
        monkeypatch.setattr(_processes.subprocess, "Popen", popen)
        begun = time.monotonic()
        try:
            with pytest.raises(_processes.ForgeWorkerTimeout, match="Main"):
                _processes.run_forge_worker("Main", run=_processes.OneShotRun(timeout=1.0))
            assert time.monotonic() - begun < 20
            assert started[0].poll() is not None
        finally:
            for proc in started:
                proc.kill()

    def test_the_timeout_is_an_os_error_a_caller_can_degrade_on(self):
        assert issubclass(_processes.ForgeWorkerTimeout, TimeoutError)


@pytest.mark.usefixtures("stub_classpath")
class TestStaleStagingIsClearedAtTheFirstLaunch:
    """A hard-killed collect-altered-cards never unstages its scripts, and
    every later Forge start on the machine then loads them. The first JVM a
    process launches clears what the last staging left, once per process."""

    @pytest.fixture
    def staged(self, tmp_path, monkeypatch):
        custom = tmp_path / "forge" / "forge-gui" / "data" / "custom" / "cards"
        custom.mkdir(parents=True)
        (custom / "bolt_altered_0a1b2c3d.txt").write_text("Name:x", encoding="utf-8")
        (custom / "my_card.txt").write_text("Name:mine", encoding="utf-8")
        (custom / _custom_cards.STAGED_MANIFEST).write_text(
            "bolt_altered_0a1b2c3d.txt", encoding="utf-8",
        )
        monkeypatch.setattr(_custom_cards, "forge_dir", lambda: tmp_path / "forge")
        monkeypatch.setattr(_processes, "clear_stale_staging", real_clear_stale_staging)
        monkeypatch.setattr(_custom_cards, "_stale_staging_checked", False)
        return custom

    def test_the_first_command_clears_and_says_so(self, staged, capsys):
        build_jvm_command(main_class="Main")

        assert not (staged / "bolt_altered_0a1b2c3d.txt").exists()
        assert (staged / "my_card.txt").exists(), "a card a person put there stays"
        assert "Removed 1 altered-card script(s)" in capsys.readouterr().out

    def test_a_missing_connector_jar_raises_before_anything_is_cleared(
        self, staged, monkeypatch, tmp_path,
    ):
        monkeypatch.setattr(_processes, "build_forge_classpath", build_forge_classpath)
        monkeypatch.setattr(_classpath, "project_root", lambda: tmp_path)

        with pytest.raises(FileNotFoundError, match="mvn install"):
            build_jvm_command(main_class="Main")
        assert (staged / "bolt_altered_0a1b2c3d.txt").exists()

    def test_it_is_checked_once_per_process(self, staged, capsys):
        build_jvm_command(main_class="Main")
        (staged / "late_altered_card.txt").write_text("Name:y", encoding="utf-8")
        (staged / _custom_cards.STAGED_MANIFEST).write_text(
            "late_altered_card.txt", encoding="utf-8",
        )

        build_jvm_command(main_class="Main")

        assert (staged / "late_altered_card.txt").exists(), (
            "a staging this run's own workers made is never taken from under them"
        )

    def test_the_manifest_is_the_one_the_staging_writes(self):
        import re

        source = (_classpath.project_root() / "forge-connector" / "src" / "main" / "java"
                  / "com" / "pricepredictor" / "connector" / "ForgeEnvironmentInitializer.java")
        declared = re.search(
            r'STAGED_MANIFEST\s*=\s*"([^"]+)"', source.read_text(encoding="utf-8"),
        )
        assert declared is not None and declared.group(1) == _custom_cards.STAGED_MANIFEST


@pytest.mark.usefixtures("stub_classpath")
class TestAStagingInUseIsLeftAlone:
    """A clean-up from any process's first JVM emptied the staging a
    collect-altered-cards still running elsewhere used, so its next recycled
    worker refused every altered-card deck. The staging run records its owner
    (PID and start time); a live owner keeps its staging."""

    @pytest.fixture
    def staged(self, tmp_path, monkeypatch):
        custom = tmp_path / "forge" / "forge-gui" / "data" / "custom" / "cards"
        custom.mkdir(parents=True)
        (custom / "bolt_altered_0a1b2c3d.txt").write_text("Name:x", encoding="utf-8")
        (custom / _custom_cards.STAGED_MANIFEST).write_text(
            "bolt_altered_0a1b2c3d.txt", encoding="utf-8",
        )
        monkeypatch.setattr(_custom_cards, "forge_dir", lambda: tmp_path / "forge")
        monkeypatch.setattr(_processes, "clear_stale_staging", real_clear_stale_staging)
        monkeypatch.setattr(_custom_cards, "_stale_staging_checked", False)
        return custom

    def _owned_by(self, staged, pid, started):
        import json

        (staged / _custom_cards.STAGING_OWNER).write_text(
            json.dumps({"pid": pid, "started": started}), encoding="utf-8",
        )

    def test_a_live_owner_keeps_its_staging_and_the_notice_names_it(self, staged, capsys):
        owner = subprocess.Popen(SLEEPER)
        try:
            self._owned_by(staged, owner.pid, _custom_cards.process_start_time(owner.pid))

            build_jvm_command(main_class="Main")

            assert (staged / "bolt_altered_0a1b2c3d.txt").exists()
            assert f"PID {owner.pid}) still runs" in capsys.readouterr().out
        finally:
            owner.kill()
            owner.wait()

    def test_a_reused_pid_is_no_owner(self, staged):
        """This process's PID with another start time: the owner is gone."""
        self._owned_by(staged, os.getpid(), 12345)

        build_jvm_command(main_class="Main")

        assert not (staged / "bolt_altered_0a1b2c3d.txt").exists()
        assert not (staged / _custom_cards.STAGING_OWNER).exists()

    def test_the_claim_names_this_process(self, tmp_path):
        real_claim_staging(tmp_path)

        assert _custom_cards.staging_owner(tmp_path) == os.getpid()

    def test_an_unreadable_manifest_is_reported_and_the_command_goes_on(self, staged, capsys):
        (staged / _custom_cards.STAGED_MANIFEST).write_bytes(b"\xff\xfe\x00bad")

        command = build_jvm_command(main_class="Main")

        assert command[-1] == "Main"
        assert "Could not clear the altered-card scripts staged" in capsys.readouterr().out

    def test_an_entry_outside_the_directory_is_never_deleted(self, staged, capsys):
        outside = staged.parent / "outside.txt"
        outside.write_text("Name:keep", encoding="utf-8")
        (staged / _custom_cards.STAGED_MANIFEST).write_text(
            f"../outside.txt\n{outside}\nbolt_altered_0a1b2c3d.txt\n", encoding="utf-8",
        )

        build_jvm_command(main_class="Main")

        assert outside.exists()
        assert not (staged / "bolt_altered_0a1b2c3d.txt").exists()
        assert "outside" in capsys.readouterr().out
