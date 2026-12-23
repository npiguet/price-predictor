"""The process a draft worker is started as."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from draft.infrastructure import draft_worker_connector
from draft.infrastructure.draft_worker_connector import DraftWorkerConnector, DraftWorkerLaunch
from tests.unit.fake_process import FakeProcess


class _Started:
    """What ``Popen`` was called with, and what was bound to this process."""

    def __init__(self) -> None:
        self.process = FakeProcess()
        self.command: list[str] = []
        self.options: dict = {}
        self.bound: list[object] = []

    def popen(self, command, **options):
        self.command, self.options = command, options
        return self.process


@pytest.fixture
def started(monkeypatch, stub_classpath) -> _Started:
    started = _Started()
    monkeypatch.setattr(draft_worker_connector.subprocess, "Popen", started.popen)
    monkeypatch.setattr(
        draft_worker_connector, "bind_to_this_process", started.bound.append)
    return started


_SHAPES = {
    "no agents": ({}, []),
    "a set": ({"set_code": "BLB"}, ["-Ddraft.set=BLB"]),
    "external agents": (
        {"external_agents": frozenset({"gen-1", "a"})}, ["-Ddraft.external.agents=a,gen-1"]),
    "a required agent": (
        {"external_agents": frozenset({"gen-3"}), "required_agent": "gen-3"},
        ["-Ddraft.external.agents=gen-3", "-Ddraft.required.agent=gen-3"]),
}


@pytest.mark.parametrize("shape", _SHAPES)
def test_the_jvm_command(shape, started, tmp_path):
    fields, properties = _SHAPES[shape]
    DraftWorkerConnector().start(DraftWorkerLaunch(
        agent_mix="forge-full:6,gen-1:2", run_id="r1", log_dir=tmp_path, **fields))
    assert started.command == [
        "java", "-Ddraft.agent.mix=forge-full:6,gen-1:2", *properties, "-Xmx1200m",
        "-cp", "fake-classpath", "com.pricepredictor.connector.DraftWorkerMain",
    ]


def test_only_a_worker_that_asks_for_picks_has_a_stdin_and_a_log(started, tmp_path):
    DraftWorkerConnector().start(DraftWorkerLaunch(agent_mix="forge-full:1"))
    assert started.options["stdin"] == started.options["stderr"] == subprocess.DEVNULL

    DraftWorkerConnector().start(DraftWorkerLaunch(
        agent_mix="gen-1:1", external_agents=frozenset({"gen-1"}), run_id="r1",
        log_dir=tmp_path / "logs"))
    assert started.options["stdin"] == subprocess.PIPE
    assert Path(started.options["stderr"].name) == tmp_path / "logs" / "worker-r1.log"
    started.options["stderr"].close()


def test_a_started_worker_dies_with_this_process(started):
    """Without external agents the worker never reads stdin and never notices a closed
    pipe: left alone after a hard kill of the supervisor, it would draft forever."""
    DraftWorkerConnector().start(DraftWorkerLaunch(agent_mix="forge-full:1"))
    assert started.bound == [started.process]
