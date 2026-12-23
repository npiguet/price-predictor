"""A stream of live drafts over fake workers."""

from __future__ import annotations

import signal
from collections.abc import Generator

from draft.application.generate_draft_data import LiveDrafts, _live_drafts
from draft.domain.draft_record import DraftRecord
from draft.infrastructure.draft_worker import DraftWorkerLaunch
from tests.unit.draft.fake_worker import FakeDraftWorker


class PoolSizeLabeler:
    """Takes the whole pool as the deck, and its size as the score."""

    def label(self, pools):
        return [(list(pool), float(len(pool))) for pool in pools]


def fake_workers(monkeypatch, *workers: FakeDraftWorker) -> list[DraftWorkerLaunch]:
    """Every worker start takes the next of ``workers``; returns the launches they get."""
    launches: list[DraftWorkerLaunch] = []
    left = iter(workers)

    def start(launch: DraftWorkerLaunch) -> FakeDraftWorker:
        launches.append(launch)
        return next(left)

    monkeypatch.setattr(_live_drafts, "start_draft_worker", start)
    return launches


class Stream:
    """The records of a run that two consecutive faults end."""

    def __init__(self, monkeypatch) -> None:
        self._monkeypatch = monkeypatch
        self.agents = None
        self.labeler = PoolSizeLabeler()
        self.launches: list[DraftWorkerLaunch] = []

    def of(self, *workers: FakeDraftWorker) -> Generator[DraftRecord, None, None]:
        self.launches = fake_workers(self._monkeypatch, *workers)
        self.drafts = LiveDrafts(
            DraftWorkerLaunch(agent_mix=[("forge-full", 1)]), self.labeler, self.agents,
            max_consecutive_faults=2)
        return self.drafts.records()

    def interrupt(self) -> None:
        signal.raise_signal(signal.SIGINT)
