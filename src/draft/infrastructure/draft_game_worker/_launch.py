"""The command a draft game worker is started with."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from forge_runner.jvm import JvmOptions, build_jvm_command


@dataclass(frozen=True, kw_only=True)
class DraftGameLaunch:
    """A worker draws its own pairings from ``pods_file`` and appends a row per match to
    ``output_file``, until it is killed."""

    pods_file: Path
    output_file: Path
    run_id: str
    best_of: int
    include_mirrors: bool


def start_draft_game_worker(launch: DraftGameLaunch) -> subprocess.Popen:
    """Start a worker; its properties are the contract of
    ``specs/022-draft-game-evaluation/contracts/pod-table.md``.

    Its output is discarded, as every match supervisor's is: Forge prints so much that a
    log per worker costs measurable time on a long run.
    """
    return subprocess.Popen(
        build_jvm_command(
            main_class="com.pricepredictor.connector.DraftGameWorkerMain",
            options=JvmOptions(
                system_properties={
                    "pods.file": str(launch.pods_file),
                    "output.file": str(launch.output_file),
                    "run.id": launch.run_id,
                    "best.of": str(launch.best_of),
                    "include.mirrors": "true" if launch.include_mirrors else "false",
                },
                xmx="1200m",
            ),
        ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
