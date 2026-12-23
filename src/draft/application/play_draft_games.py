"""[play-draft-games] Forge matches between the decks of one pod's drafters.

The workers draw their own pairings; what is left here is to count the rows they add to
the output file: that is the progress, the stopping condition and the summary.
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from draft.infrastructure.draft_game_worker import (
    DraftGameLaunch,
    PodTable,
    start_draft_game_worker,
)
from forge_runner.worker_pool import ForgeWorkerPool, PoolOptions

__all__ = ["PlayDraftGamesConfig", "play_draft_games"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PlayDraftGamesConfig:
    output_path: Path
    #: Matches to add; None plays until interrupted.
    n_pairings: int | None = None
    best_of: int = 3
    include_mirrors: bool = False
    workers: int = 12


@dataclass(frozen=True, slots=True)
class RunSummary:
    """What a run added to the output file."""

    matches_played: int
    elapsed_seconds: float
    output_path: Path
    interrupted: bool = False

    def format(self) -> str:
        return "\n".join((
            "",
            "=== play-draft-games ===",
            f"matches played   {self.matches_played}",
            f"elapsed          {_format_elapsed(self.elapsed_seconds)}",
            f"output           {self.output_path}",
        ))


def _format_elapsed(seconds: float) -> str:
    """``38m 12s``, or ``1h 02m 03s`` past an hour."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def play_draft_games(config: PlayDraftGamesConfig, pods: PodTable) -> RunSummary:
    """Play pairings drawn from ``pods`` until ``config.n_pairings`` matches are added or
    an interrupt; prints and returns the summary. Raises ``WorkerStartError`` when no
    worker can be started."""
    started = time.monotonic()
    # Closed at once: Windows deletes no file that is still open here.
    handle, name = tempfile.mkstemp(prefix="draft-pods-", suffix=".txt")
    os.close(handle)
    pods_file = Path(name)
    try:
        pods.write(pods_file)
        print(f"Pod table: {pods.drafters} drafters -> {pods_file}")
        if diverted := pods.diverted_line():
            print(diverted)
        played, interrupted = _play(config, pods_file)
    finally:
        pods_file.unlink(missing_ok=True)
    summary = RunSummary(
        played, time.monotonic() - started, config.output_path, interrupted=interrupted)
    print(summary.format())
    return summary


def _play(config: PlayDraftGamesConfig, pods_file: Path) -> tuple[int, bool]:
    """The matches a pool of workers added, and whether it was interrupted."""
    launch = DraftGameLaunch(
        pods_file=pods_file, output_file=config.output_path, run_id=str(uuid.uuid4()),
        best_of=config.best_of, include_mirrors=config.include_mirrors)
    target = config.n_pairings
    before = 0  # rows of earlier runs, which count for nothing

    def enough(rows: int) -> bool:
        return rows - before >= target

    pool = ForgeWorkerPool(
        worker_count=config.workers,
        spawn_worker=lambda _slot: start_draft_game_worker(launch),
        output_path=config.output_path,
        options=PoolOptions(should_stop=None if target is None else enough),
    )
    before = pool.output_line_count()
    pool.run()
    return max(0, pool.output_line_count() - before), pool.interrupted
