"""The persistent, size-capped log file of each worker slot."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

from forge_runner.worker_pool._log_files import WorkerLogFiles


class TestWorkerLogFiles:
    """F4: a real, findable destination for the five latched effect-record
    failure reporters, in place of the DEVNULL every collecting worker wrote
    to before."""

    def test_get_creates_the_directory_and_a_file_named_by_run_and_worker(
        self, tmp_path,
    ):
        logs = WorkerLogFiles(tmp_path / "records", "run-1")
        handle = logs.get(3)
        try:
            assert handle.closed is False
            path = tmp_path / "records" / "run-1.3.log"
            assert path.exists()
            assert logs.path_for(3) == path
        finally:
            logs.close_all()

    def test_a_restart_reuses_the_same_handle(self, tmp_path):
        logs = WorkerLogFiles(tmp_path, "run-1")
        first = logs.get(0)
        second = logs.get(0)
        try:
            assert first is second
        finally:
            logs.close_all()

    def test_different_workers_get_different_files(self, tmp_path):
        logs = WorkerLogFiles(tmp_path, "run-1")
        try:
            assert logs.get(0) is not logs.get(1)
            assert logs.path_for(0) != logs.path_for(1)
        finally:
            logs.close_all()

    def test_a_line_written_by_a_child_process_is_on_disk_after_a_restart(
        self, tmp_path,
    ):
        """Stands in for what a real worker does: write through the handle
        Popen was given, exit, and the next Popen call reuses the slot's log
        rather than losing what was already written to it."""
        logs = WorkerLogFiles(tmp_path, "run-1")
        for lifetime in (1, 2):  # the same slot, a new process each time
            handle = logs.get(0)
            subprocess.run(
                [sys.executable, "-c",
                 f"import sys; print('reporter line from JVM lifetime {lifetime}');"
                 f" print('on stderr {lifetime}', file=sys.stderr)"],
                stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=60,
            )
        logs.close_all()

        content = logs.path_for(0).read_text(encoding="utf-8")
        assert "lifetime 1" in content and "on stderr 1" in content
        assert "lifetime 2" in content and "on stderr 2" in content

    def test_rotates_past_the_cap_and_keeps_one_backup_generation(self, tmp_path):
        logs = WorkerLogFiles(tmp_path, "run-1", max_bytes=10)
        first = logs.get(0)
        first.write(b"0123456789 - more than ten bytes")
        first.flush()

        second = logs.get(0)
        try:
            assert second is not first
            assert first.closed
            backup = tmp_path / "run-1.0.log.1"
            assert backup.exists()
            assert b"more than ten bytes" in backup.read_bytes()
            # The rotated-in replacement starts empty, not appended past the cap.
            assert logs.path_for(0).stat().st_size == 0
        finally:
            logs.close_all()

    def test_a_second_rotation_replaces_the_first_backup_rather_than_accumulating(
        self, tmp_path,
    ):
        # Each iteration's get(0) writes past max_bytes, so the *next*
        # iteration's get(0) is what rotates it out: after 3 iterations,
        # generation 2 is still the live file and generation 1 -- not 0 -- is
        # the backup, replaced rather than joined by an earlier one.
        logs = WorkerLogFiles(tmp_path, "run-1", max_bytes=5)
        for i in range(3):
            handle = logs.get(0)
            handle.write(f"generation {i} is over five bytes long".encode())
            handle.flush()
        logs.close_all()

        # Exactly current + one backup, however many rotations happened.
        matches = sorted(tmp_path.glob("run-1.0.log*"))
        assert [p.name for p in matches] == ["run-1.0.log", "run-1.0.log.1"]
        assert b"generation 2" in (tmp_path / "run-1.0.log").read_bytes()
        backup = (tmp_path / "run-1.0.log.1").read_bytes()
        assert b"generation 1" in backup
        assert b"generation 0" not in backup

    def test_a_rotation_failure_degrades_rather_than_raising(self, tmp_path):
        """On Windows especially, a rename can lose to a concurrent reader
        with the file still open. The failure must not propagate out of
        ``get`` -- which ``spawn_worker`` calls directly -- into
        ``ForgeWorkerPool._monitor_worker``'s bare ``except Exception``, which
        retries with no backoff: a tight respawn/print loop instead of a log
        that just missed one rotation.

        The test also pins that the closed handle is not registered after the
        failure. The ``try/except`` around the rename alone does not
        guarantee that, because ``get`` always reassigns
        ``self._open[worker_id]`` before returning on every path that does
        not raise. What the ``del self._open[worker_id]`` ahead of the rename
        guards is a handle leaking out to a call between the failed close and
        the reassignment, which a single-threaded test cannot observe by
        calling ``get`` again (a second real rotation could kick in once the
        writes below push the file back over the cap, returning a third,
        equally valid handle rather than exposing a stale one). Reading
        ``logs._open`` directly below -- after the patched block, before any
        further write -- is what actually pins "not still the closed one",
        without that confound.
        """
        logs = WorkerLogFiles(tmp_path, "run-1", max_bytes=10)
        first = logs.get(0)
        first.write(b"0123456789 - more than ten bytes")
        first.flush()

        with patch("pathlib.Path.rename", side_effect=OSError("boom")):
            second = logs.get(0)  # must not raise
        try:
            assert second is not first
            assert first.closed
            assert second.closed is False
            # Rotation failed, so nothing was moved to a ".1" backup --
            # the oversized file is still the live one, appended to rather
            # than replaced.
            assert not (tmp_path / "run-1.0.log.1").exists()
            # The registry holds the fresh handle, not a stale reference to
            # the one this method already closed.
            assert logs._open[0] is second
            second.write(b"more, past the cap the failed rotation left it at")
            second.flush()  # a closed-handle bug would raise ValueError here
        finally:
            logs.close_all()

    def test_a_rotation_failure_is_reported(self, tmp_path, capsys):
        logs = WorkerLogFiles(tmp_path, "run-1", max_bytes=10)
        first = logs.get(0)
        first.write(b"0123456789 - more than ten bytes")
        first.flush()

        with patch("pathlib.Path.rename", side_effect=OSError("boom")):
            logs.get(0)
        logs.close_all()

        assert "boom" in capsys.readouterr().out

    def test_a_failed_close_during_rotation_still_degrades_rather_than_raising(
        self, tmp_path,
    ):
        """``handle.close()`` itself, immediately ahead
        of the rename, was still unguarded -- only the rename and the stat
        above it were. A ``close()`` that raises must not stop rotation (or
        the eventual reopen) from completing.

        ``_io.BufferedWriter`` is a C-level, immutable type -- neither
        ``patch.object(type(first), "close", ...)`` nor an instance-level
        patch can override its ``close`` (Python itself raises ``TypeError:
        cannot set 'close' attribute of immutable type``), so this swaps a
        thin wrapper into ``logs``'s own registry instead: a legitimate
        white-box substitution for a real handle whose ``close()`` raises,
        matching real file semantics (the resource is still released even
        when the underlying OS call fails) by closing the real handle before
        raising.
        """
        logs = WorkerLogFiles(tmp_path, "run-1", max_bytes=10)
        first = logs.get(0)
        first.write(b"0123456789 - more than ten bytes")
        first.flush()

        class RaisingCloseHandle:
            def __init__(self, real):
                self._real = real
                self.closed = False

            def close(self):
                self._real.close()
                self.closed = True
                raise OSError("boom")

            def write(self, data):
                return self._real.write(data)

            def flush(self):
                self._real.flush()

        logs._open[0] = RaisingCloseHandle(first)

        second = logs.get(0)  # must not raise, despite close() raising above
        try:
            assert second is not first
            assert second.closed is False
            second.write(b"still writable after a close() that raised")
            second.flush()
        finally:
            logs.close_all()

    def test_close_all_closes_every_open_handle(self, tmp_path):
        logs = WorkerLogFiles(tmp_path, "run-1")
        handles = [logs.get(i) for i in range(3)]

        logs.close_all()

        assert all(h.closed for h in handles)

    def test_close_all_is_safe_to_call_twice(self, tmp_path):
        logs = WorkerLogFiles(tmp_path, "run-1")
        logs.get(0)
        logs.close_all()
        logs.close_all()  # must not raise

    def test_close_all_with_nothing_ever_opened_is_a_noop(self, tmp_path):
        WorkerLogFiles(tmp_path, "run-1").close_all()  # must not raise
