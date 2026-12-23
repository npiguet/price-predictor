"""The process a draft worker is started as."""

from __future__ import annotations

import pytest

from draft.infrastructure import draft_worker_connector
from draft.infrastructure.draft_worker_connector import DraftWorkerConnector, DraftWorkerLaunch
from tests.unit.fake_process import FakeProcess


def test_a_started_worker_dies_with_this_process(monkeypatch: pytest.MonkeyPatch, stub_classpath):
    """Without external agents the worker never reads stdin and never notices a closed
    pipe: left alone after a hard kill of the supervisor, it would draft forever."""
    worker = FakeProcess()
    bound: list[object] = []
    monkeypatch.setattr(draft_worker_connector.subprocess, "Popen", lambda *_a, **_k: worker)
    monkeypatch.setattr(
        draft_worker_connector, "bind_to_this_process", bound.append, raising=False)

    started = DraftWorkerConnector().start(DraftWorkerLaunch(agent_mix="forge-full:1"))

    assert started is worker
    assert bound == [worker]
