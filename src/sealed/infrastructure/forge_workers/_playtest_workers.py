"""The playtest workers' watchdog: one PlaytestWorkerMain JVM per matches
file, polled, and killed and restarted when it stalls or fails."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from price_predictor.infrastructure import forge_classpath, jvm_processes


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


def outcome_file_path(matches_file: Path) -> Path:
    """The outcomes file a worker writes beside its matches file."""
    return Path(str(matches_file) + "-outcomes.txt")


def worker_command(matches_file: Path, best_of: int = 3) -> list[str]:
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
        worker_command(matches_file, best_of=best_of),
        stdout=log_file, stderr=log_file, start_new_session=True,
    )


def spawn_workers(
    split_files: list[Path],
    outcome_files: list[Path],
    *,
    best_of: int,
) -> list[_ManagedWorker]:
    now = time.monotonic()
    workers: list[_ManagedWorker] = []
    for matches_file, outcomes_file in zip(split_files, outcome_files):
        log_path = matches_file.with_suffix(".worker.log")
        log_file = log_path.open("ab")
        proc = _spawn(matches_file, log_file, best_of)
        workers.append(_ManagedWorker(
            proc=proc,
            matches_file=matches_file,
            outcomes_file=outcomes_file,
            log_file=log_file,
            last_count=_count_outcomes(outcomes_file),
            last_progress=now,
        ))
    return workers

def poll_until_done(
    workers: list[_ManagedWorker],
    *,
    best_of: int,
    idle_timeout_s: float,
    poll_interval_s: float,
) -> None:
    while True:
        all_done = True
        for w in workers:
            if w.done:
                continue
            if _poll_worker(
                w, best_of=best_of, idle_timeout_s=idle_timeout_s,
            ):
                all_done = False
        if all_done:
            break
        time.sleep(poll_interval_s)

def _poll_worker(
    w: _ManagedWorker,
    *,
    best_of: int,
    idle_timeout_s: float,
) -> bool:
    """Advance one worker's state. Returns True if it's still running."""
    rc = w.proc.poll()

    if rc == 0:
        print(f"Worker completed: {w.matches_file.name}")
        w.done = True
        return False

    if rc is not None:
        print(f"Worker restarted (rc={rc}): {w.matches_file.name}")
        _restart(w, best_of)
        return True

    current_count = _count_outcomes(w.outcomes_file)
    now = time.monotonic()
    if current_count > w.last_count:
        w.last_count = current_count
        w.last_progress = now
    elif now - w.last_progress >= idle_timeout_s:
        print(f"Worker restarted (idle): {w.matches_file.name}")
        jvm_processes.kill_process_tree(w.proc)
        _restart(w, best_of)
    return True

def _restart(w: _ManagedWorker, best_of: int) -> None:
    w.proc = _spawn(w.matches_file, w.log_file, best_of)
    w.last_count = _count_outcomes(w.outcomes_file)
    w.last_progress = time.monotonic()
