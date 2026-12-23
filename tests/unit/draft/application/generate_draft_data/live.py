"""A stream of live drafts over fake workers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from draft.application.generate_draft_data import (
    GenerateDraftDataConfig,
    GenerateDraftDataSupervisor,
)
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

    monkeypatch.setattr("draft.application.generate_draft_data.start_draft_worker", start)
    return launches


class Stream:
    """The records of a run that two consecutive faults end."""

    def __init__(self, monkeypatch) -> None:
        self._monkeypatch = monkeypatch
        self.agents = None
        self.labeler = PoolSizeLabeler()
        self.launches: list[DraftWorkerLaunch] = []

    def of(self, *workers: FakeDraftWorker) -> Iterator[DraftRecord]:
        self.launches = fake_workers(self._monkeypatch, *workers)
        self.drafts = GenerateDraftDataSupervisor(GenerateDraftDataConfig(
            n_drafts=0, agent_mix=[("forge-full", 1)], scorer_checkpoint=Path("s.pt"),
            cards_path=Path("cards"), output_path=Path("d.jsonl"), worker_log_dir=Path("logs"),
            max_consecutive_faults=2), registry=self.agents)
        type(self.drafts).interrupted = property(lambda drafts: drafts._shutdown.is_set())
        labels = self.agents.external_labels if self.agents else frozenset()
        return self.drafts.iter_records(
            self.drafts._default_launch_worker(labels), self.labeler)

    def interrupt(self) -> None:
        self.drafts._shutdown.set()
