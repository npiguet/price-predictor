"""A collection run's worker logs: where each slot's log and stop file are, and what the logs say.

Each scan reads only what the logs gained since the last one, from the last
complete line on, so a line the worker is still writing is read whole next
time. A slot's log rotated past its size cap (``WorkerLogFiles``) is noticed
by its file changing identity: the rest of the rotated file is read before
the new one. Rotated twice between scans, the generation read so far is gone
(the second rotation replaced its ``.1``): the loss is counted as
``log_unread``, and the ``.1`` there now, never read, is read whole.

The same reading follows each slot's status lines, the counts each worker
JVM prints and no failure lines (``_status_line.SlotStatuses``), and keeps
the run's first one, whose engine every later lifetime's is compared with
(``_status_line.judge_engine``). A line carrying the status prefix that
does not parse is a failure line of its own kind,
``status_line_unreadable``; and a run whose workers named their shards or
played a match while no lifetime printed a line that parses is refused.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import IO

from forge_runner.conversion_record import recorded_collection_version
from forge_runner.worker_pool._failure_lines import WorkerFailure, WorkerFailures
from forge_runner.worker_pool._log_files import WorkerLogFiles
from forge_runner.worker_pool._status_line import (
    EngineCheck,
    EngineVerdict,
    SlotStatuses,
    WorkerEngineRefused,
    WorkerStatus,
    directed_fork_tally_document,
    engine_document,
    fork_refusal_document,
    hook_failure_document,
    judge_engine,
    render_fork_refusals,
    render_hook_failures,
)
from forge_runner.worker_pool._stops import GracefulStop, WorkerStopSettings

#: Under a run directory: the folder of its worker logs.
_LOGS_DIR = "logs"


class WorkerLogScan:
    """Failure lines added to a set of log files since the last scan."""

    def __init__(self) -> None:
        #: Per log path: the file's identity and how far it has been read.
        self._read: dict[Path, tuple[int, int]] = {}
        #: Per log path: the status lines its worker JVMs printed.
        self._statuses: dict[Path, SlotStatuses] = {}
        #: The first status line any scan read, in path order within a scan.
        self._first: WorkerStatus | None = None
        #: Whether a worker had named its shard by the scan before the last.
        self._named_shard_before = False

    def scan(self, paths: Iterable[Path]) -> WorkerFailures:
        """The failure lines ``paths`` gained since the last scan."""
        failures = WorkerFailures()
        self._named_shard_before = self.named_shard()
        for path in paths:
            self._scan_one(Path(path), failures)
        if self._first is None:
            self._first = next(
                (status for slot in self._statuses.values()
                 for status in slot.lifetimes.values()), None)
        return failures

    def named_shard(self, *, before_the_last_scan: bool = False) -> bool:
        """Whether a worker printed the line naming its shard, in any scan or
        in a scan before the last one: a worker prints its status line just
        after, so one seen a status interval ago without one never printed it."""
        if before_the_last_scan:
            return self._named_shard_before
        return any(slot.named_shard for slot in self._statuses.values())

    def first_status(self) -> WorkerStatus | None:
        """The run's first status line: its first worker lifetime's engine."""
        return self._first

    def engine_verdict(
        self, run_version: int | None = None, *, silent: bool = False,
    ) -> EngineVerdict:
        """The first lifetime's engine against ``run_version``, and
        every lifetime read so far whose engine differs from it
        (``_status_line.judge_engine``); ``silent`` when the caller saw
        workers that should have printed a status line by now."""
        return judge_engine(
            self._first, self._statuses.values(),
            run_version=run_version, silent=silent,
        )

    def hook_failures(self) -> dict[str, dict[str, int]]:
        """The hook-failure counts every log read so far reports, summed
        (``_status_line.hook_failure_document``)."""
        return hook_failure_document(self._statuses.values())

    def fork_refusals(self) -> dict[str, int]:
        """The fork refusals every log read so far reports, summed
        (``_status_line.fork_refusal_document``)."""
        return fork_refusal_document(self._statuses.values())

    def directed_fork_tally(self) -> dict[str, dict[str, int]]:
        """The directed fork tallies every log read so far reports, summed
        (``_status_line.directed_fork_tally_document``)."""
        return directed_fork_tally_document(self._statuses.values())

    def _scan_one(self, path: Path, failures: WorkerFailures) -> None:
        statuses = self._statuses.setdefault(path, SlotStatuses())
        identity = _inode(path)
        if identity is None:
            return
        known, offset = self._read.get(path, (identity, 0))
        if known != identity:
            self._finish_rotated(path, known, offset, failures)
            offset = 0
        self._read[path] = (identity, _read_lines(path, offset, failures, statuses))

    def _finish_rotated(
        self, path: Path, known: int, offset: int, failures: WorkerFailures,
    ) -> None:
        """Rotated: the file read so far is ``.1`` now, unless a second
        rotation replaced it; finish whichever generation is there."""
        statuses = self._statuses[path]
        rotated = path.with_name(path.name + ".1")
        rotated_identity = _inode(rotated)
        if rotated_identity == known:
            _read_lines(rotated, offset, failures, statuses)
            return
        failures.add(
            WorkerFailure.LOG_UNREAD,
            f"{path}: rotated at least twice between scans; the "
            "generation read so far is gone",
        )
        if rotated_identity is not None:
            _read_lines(rotated, 0, failures, statuses)


class WorkerLogs:
    """Each worker slot's log and stop file of one collection run, under its
    run directory's ``logs/``, and what the logs say: failure lines, hook
    failures, fork refusals and the workers' engine."""

    def __init__(
        self, run_dir: Path, run_id: str, worker_count: int, *, allow_degraded: bool = False,
    ) -> None:
        self._run_dir = Path(run_dir)
        #: The run directory's ``logs/`` (``.claude/skills/artifact-layout/SKILL.md``).
        self.directory = self._run_dir / _LOGS_DIR
        self._files = WorkerLogFiles(self.directory, run_id)
        self._worker_count = worker_count
        self._scan = WorkerLogScan()
        #: Every failure line found so far, by kind.
        self.totals = WorkerFailures()
        #: The judgement of the workers' engine, at every scan.
        self._engine = EngineCheck(allow_degraded=allow_degraded)
        #: Whether :meth:`review_engine` has handed its refusal back.
        self._refusal_told = False
        #: Whether a match had been played before the last scan began.
        self._played = False
        #: The collection version of the connector JAR the run checked, as its
        #: ``run.json`` records it, every lifetime's engine judged against it.
        self._run_version = recorded_collection_version(self._run_dir)

    def log_file(self, worker_id: int) -> IO[bytes]:
        """The open log of slot ``worker_id``, the same one across the slot's
        restarts. Raises :class:`OSError` naming a log that cannot be opened,
        which fails the spawn."""
        return self._files.get(worker_id)

    def stop_file(self, worker_id: int) -> Path:
        """The file whose existence asks slot ``worker_id``'s worker to stop
        at its game's end."""
        return self._files.stop_path_for(worker_id)

    def graceful_stop(self, settings: WorkerStopSettings) -> GracefulStop:
        """The stop protocol for a pool whose workers log here."""
        return self._files.graceful_stop(settings)

    def close(self) -> None:
        """Close every log opened so far; safe to call more than once."""
        self._files.close_all()

    def scan(self, progress_file: Path) -> WorkerFailures:
        """The failure lines every slot's log gained since the last scan, added
        to :attr:`totals`.

        ``progress_file``, which gains a line for each match a worker completes,
        is read before the logs: a match counted there was played by a worker
        that had printed its status line, so the scan that follows must find it."""
        self._played = _has_a_line(progress_file)
        found = self._scan.scan(
            self._files.path_for(slot) for slot in range(self._worker_count)
        )
        self.totals.merge(found)
        return found

    def review_engine(self, *, ended: bool = False) -> tuple[str | None, str | None]:
        """Judge the engine the status lines read so far show: the
        ``--allow-degraded`` warning and the reason to stop the run, each
        handed back once a run and None otherwise.

        No status line that parses is a reason once a match was played before
        the last scan, once a worker named its shard a scan before the last,
        or, ``ended`` (every worker has ended, so its log is whole), once one
        named its shard at all."""
        silent = self._played or self._scan.named_shard(before_the_last_scan=not ended)
        warning = self._engine.review(
            self._scan.engine_verdict(self._run_version, silent=silent))
        refusal = None if self._refusal_told else self._engine.refusal
        self._refusal_told = self._engine.refusal is not None
        return warning, refusal

    def raise_if_engine_refused(self) -> None:
        """Raise :class:`WorkerEngineRefused` when the run ended for its
        workers' engine, naming where its records stay."""
        if self._engine.refusal is not None:
            raise WorkerEngineRefused(
                f"{self._engine.refusal}. The records written before the stop stay under "
                f"{self._run_dir}"
            )

    def hook_failure_summary(self) -> str | None:
        """The latest hook-failure counts the workers printed, summed over
        every worker JVM of the run, in one line; None without any."""
        failures = self._scan.hook_failures()
        return render_hook_failures(failures) if any(failures.values()) else None

    def fork_refusal_summary(self) -> str | None:
        """The latest fork refusal tallies the workers printed, summed over
        every worker JVM of the run, in one line: expected, never a failure.
        None without any."""
        refusals = self._scan.fork_refusals()
        return render_fork_refusals(refusals) if refusals else None

    def directed_fork_tally(self) -> dict[str, dict[str, int]]:
        """The latest directed fork tallies the workers printed, per rule,
        summed over every worker JVM of the run."""
        return self._scan.directed_fork_tally()

    def manifest_fields(self) -> dict:
        """The totals as ``run.json`` records them; ``engine_refusal``, why
        the run stopped for its workers' engine, only when it did."""
        refusal = self._engine.refusal
        first = self._scan.first_status()
        return {
            **({"engine_refusal": refusal} if refusal else {}),
            "worker_failures": self.totals.as_dict(),
            "worker_failure_examples": dict(self.totals.examples),
            "hook_failures": self._scan.hook_failures(),
            "fork_refusals": self._scan.fork_refusals(),
            "directed_fork_tally": self.directed_fork_tally(),
            "worker_engine": None if first is None else engine_document(first),
        }


def _has_a_line(progress_file: Path) -> bool:
    try:
        with open(progress_file, "rb") as progress:
            return bool(progress.readline())
    except OSError:
        return False


def _inode(path: Path) -> int | None:
    """The file's identity, or None when it cannot be statted."""
    try:
        return os.stat(path).st_ino
    except OSError:
        return None


def _read_lines(
    path: Path, offset: int, failures: WorkerFailures, statuses: SlotStatuses,
) -> int:
    """Count the failure lines of ``path`` from ``offset`` to its last complete
    line, and follow its status lines; the offset just past that line."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
    except OSError:
        return offset
    end = chunk.rfind(b"\n")
    if end < 0:
        return offset
    for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
        failures.add_line(line)
        if not statuses.add_line(line):
            failures.add(WorkerFailure.STATUS_LINE_UNREADABLE, line)
    return offset + end + 1
