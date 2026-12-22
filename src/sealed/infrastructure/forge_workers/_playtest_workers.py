"""The playtest workers' watchdog: one PlaytestWorkerMain JVM per matches
file, polled, and killed and restarted when it stalls or fails."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from price_predictor.infrastructure import forge_classpath, jvm_processes
from sealed.infrastructure.forge_workers._round_robin import outcomes_file_of

#: How long a worker may go without writing an outcome before it is restarted.
_IDLE_TIMEOUT_S = 300.0
_POLL_INTERVAL_S = 10.0


@dataclass
class _ManagedWorker:
    """Tracks one playtest worker through its spawn / restart lifecycle."""

    proc: subprocess.Popen
    matches_file: Path
    outcomes_file: Path
    log_file: IO[bytes]
    last_count: int
    last_progress: float
    done: bool = False


def _count_outcomes(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _worker_command(matches_file: Path, best_of: int) -> list[str]:
    """The Java command of a playtest worker."""
    return jvm_processes.build_jvm_command(
        main_class="com.pricepredictor.connector.PlaytestWorkerMain",
        classpath=forge_classpath.build_forge_classpath(),
        options=jvm_processes.JvmOptions(
            system_properties={
                "matches.file": str(matches_file),
                "best.of": str(best_of),
            },
            xmx="1200m",
        ),
    )


def _spawn(matches_file: Path, log_file: IO[bytes], best_of: int) -> subprocess.Popen:
    return subprocess.Popen(
        _worker_command(matches_file, best_of),
        stdout=log_file, stderr=log_file, start_new_session=True,
    )


def run_workers(matches_files: list[Path], best_of: int) -> None:
    """Play every match of ``matches_files``, one worker per file, in parallel.

    A worker that writes no outcome for ``_IDLE_TIMEOUT_S``, or exits with a
    non-zero code, is killed and restarted on the same file. A worker skips as
    many matches as its outcomes file has lines, so it resumes where the
    previous attempt left off.
    """
    workers = [_start(matches_file, best_of) for matches_file in matches_files]
    try:
        while not _all_done(workers, best_of):
            time.sleep(_POLL_INTERVAL_S)
    finally:
        for w in workers:
            w.log_file.close()


def _start(matches_file: Path, best_of: int) -> _ManagedWorker:
    outcomes_file = outcomes_file_of(matches_file)
    log_file = matches_file.with_suffix(".worker.log").open("ab")
    return _ManagedWorker(
        proc=_spawn(matches_file, log_file, best_of),
        matches_file=matches_file,
        outcomes_file=outcomes_file,
        log_file=log_file,
        last_count=_count_outcomes(outcomes_file),
        last_progress=time.monotonic(),
    )


def _all_done(workers: list[_ManagedWorker], best_of: int) -> bool:
    """Advance every worker still running; whether none is left."""
    for w in workers:
        if not w.done:
            _poll_worker(w, best_of)
    return all(w.done for w in workers)


def _poll_worker(w: _ManagedWorker, best_of: int) -> None:
    """Advance one worker's state: finished, restarted, or left running."""
    rc = w.proc.poll()

    if rc == 0:
        print(f"Worker completed: {w.matches_file.name}")
        w.done = True
        return

    if rc is not None:
        print(f"Worker restarted (rc={rc}): {w.matches_file.name}")
        _restart(w, best_of)
        return

    current_count = _count_outcomes(w.outcomes_file)
    now = time.monotonic()
    if current_count > w.last_count:
        w.last_count = current_count
        w.last_progress = now
    elif now - w.last_progress >= _IDLE_TIMEOUT_S:
        print(f"Worker restarted (idle): {w.matches_file.name}")
        jvm_processes.kill_process_tree(w.proc)
        _restart(w, best_of)


def _restart(w: _ManagedWorker, best_of: int) -> None:
    w.proc = _spawn(w.matches_file, w.log_file, best_of)
    w.last_count = _count_outcomes(w.outcomes_file)
    w.last_progress = time.monotonic()
