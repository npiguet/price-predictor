"""The match workers a unit test starts, with no JVM behind them."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import IO

from sealed.infrastructure.forge_workers import WorkerLaunch

Spawn = Callable[[WorkerLaunch, "IO[bytes] | None"], subprocess.Popen]


class WorkerStarts:
    """What stands in for ``WorkerLaunch.start`` during a test (the
    ``worker_starts`` fixture): it keeps each launch started and the log file
    the start was handed, and answers with ``spawn``'s process. A test that
    wants another process than the fixture's sets ``spawn``."""

    def __init__(self, spawn: Spawn) -> None:
        self.spawn = spawn
        self.launches: list[WorkerLaunch] = []
        self.log_files: list[IO[bytes] | None] = []

    def start(self, launch: WorkerLaunch, log_file: IO[bytes] | None) -> subprocess.Popen:
        self.launches.append(launch)
        self.log_files.append(log_file)
        return self.spawn(launch, log_file)
