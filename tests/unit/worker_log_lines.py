"""How the lines a match worker logs are read back, for tests of a worker's log.

``worker_status_line.py`` beside it writes such lines."""

from __future__ import annotations

from pathlib import Path

from forge_runner.worker_pool._log_mark import stop_line_of
from forge_runner.worker_pool._status_line import parse_status_line
from forge_runner.worker_pool._stops import STARTUP_LINE, STOPPED_LINE

__all__ = ["STARTUP_LINE", "STOPPED_LINE", "parse_status_line", "slot_log", "stop_line_of"]


def slot_log(run_dir: Path, run_id: str, slot: int = 0) -> Path:
    """The log of worker slot ``slot`` in a collection's run directory, the
    folder made: a test writes there what the slot's worker prints."""
    path = run_dir / "logs" / f"{run_id}.{slot}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
