"""The process a draft game worker is started as."""

from __future__ import annotations

from pathlib import Path

from draft.infrastructure.draft_game_worker import (
    DraftGameLaunch,
    _launch,
    start_draft_game_worker,
)


def test_the_jvm_command(monkeypatch, stub_classpath):
    started = []
    monkeypatch.setattr(
        _launch.subprocess, "Popen", lambda command, **_options: started.append(command))
    start_draft_game_worker(DraftGameLaunch(
        pods_file=Path("pods.txt"), output_file=Path("games.txt"), run_id="r1", best_of=3,
        include_mirrors=True))
    assert started == [[
        "java", "-Dpods.file=pods.txt", "-Doutput.file=games.txt", "-Drun.id=r1",
        "-Dbest.of=3", "-Dinclude.mirrors=true", "-Xmx1200m", "-cp", "fake-classpath",
        "com.pricepredictor.connector.DraftGameWorkerMain",
    ]]
