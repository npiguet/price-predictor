"""Labeled drafts from one resident draft worker, for as long as they are asked for."""

from __future__ import annotations

import signal
import threading
import uuid
from collections.abc import Generator, Iterator
from dataclasses import replace
from datetime import datetime, timezone

from draft.application.generate_draft_data._deck_labeler import DeckLabeler
from draft.application.piloted_drafters import AgentRegistry, PickFault
from draft.application.progress_log import log
from draft.domain.draft_record import Drafter, DraftRecord
from draft.infrastructure.draft_worker import (
    Abandoned,
    DraftTranscript,
    DraftWorker,
    DraftWorkerLaunch,
    MalformedPickRequest,
    PickRequest,
    start_draft_worker,
)


class MaxConsecutiveFaultsError(RuntimeError):
    """Too many drafts in a row were abandoned on a pick fault (FR-016)."""


class LiveDrafts:
    """Complete, labeled draft records, one at a time and without end.

    ``agents`` pilot the drafters whose names they are bound to; a draft one of them has
    no pick for is dropped, and ``max_consecutive_faults`` of those in a row raise
    :class:`MaxConsecutiveFaultsError`.
    """

    def __init__(
        self, launch: DraftWorkerLaunch, labeler: DeckLabeler,
        agents: AgentRegistry | None = None, *, max_consecutive_faults: int,
    ) -> None:
        #: Names the run in every record and in the worker's log.
        self.run_id = str(uuid.uuid4())
        self._launch = replace(
            launch, run_id=self.run_id,
            external_agents=agents.external_labels if agents else frozenset())
        self._labeler = labeler
        self._agents = agents
        self._max_consecutive_faults = max_consecutive_faults
        self._consecutive_faults = 0
        self._shutdown = threading.Event()

    @property
    def interrupted(self) -> bool:
        """Whether Ctrl-C or a termination signal ended the records."""
        return self._shutdown.is_set()

    def records(self) -> Generator[DraftRecord, None, None]:
        """The records, until an interrupt, which this takes over from here on. The caller
        closes them, in a ``finally``: that stops the worker.

        The worker starts at the first pull, is replaced when it dies, and stays up
        between pulls. It never runs ahead: it waits for the answer to every pick it asks
        for, so all of a draft's piloted picks are made by one version of the weights.
        """
        self._take_over_interrupts()
        return self._stream()

    def _take_over_interrupts(self) -> None:
        def handler(_signum, _frame) -> None:
            self._shutdown.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def _stream(self) -> Generator[DraftRecord, None, None]:
        while not self.interrupted:
            worker = start_draft_worker(self._launch)
            exited = yield from self._records_of(worker)
            if not self.interrupted:
                reason = "exited" if exited else "crashed"
                log(f"Worker {reason} (code {worker.returncode}); restarting...")

    def _records_of(
        self, worker: DraftWorker,
    ) -> Generator[DraftRecord, None, bool]:
        """One worker's records; then it is stopped. Returns whether its output ended by
        itself, and not because it could no longer be answered."""
        try:
            for event in worker.events(self._shutdown):
                if isinstance(event, DraftTranscript):
                    yield from self._recorded(event)
                elif not self._handled(event, worker):
                    return False
            return True
        except MalformedPickRequest as exc:
            log(f"ERROR malformed pick request — dropping draft, restarting worker: {exc}")
            self._register_fault()
            return False
        finally:
            worker.stop()

    def _recorded(self, transcript: DraftTranscript) -> Iterator[DraftRecord]:
        """The draft's record, or nothing when it is malformed or cannot be labeled."""
        try:
            record = self._labeled(transcript)
        except Exception as exc:  # noqa: BLE001 — skip the draft, keep the worker
            log(f"Skipping unparseable transcript: {exc}")
            return
        self._consecutive_faults = 0
        self._forget(record.draft_id)
        yield record

    def _labeled(self, transcript: DraftTranscript) -> DraftRecord:
        """The finished draft as a complete record. A pool that yields no legal deck gives
        an empty deck and no score (FR-007, FR-014)."""
        labeled = self._labeler.label(transcript.draft_pools())
        return DraftRecord(
            draft_id=transcript.draft_id,
            run_id=self.run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            drafters=[
                Drafter(agent=agent, deck=deck, deck_score=score)
                for agent, (deck, score) in zip(transcript.agents, labeled)
            ],
            boosters=transcript.boosters,
        )

    def _handled(self, event: PickRequest | Abandoned, worker: DraftWorker) -> bool:
        """Answer a pick request, or count an abandoned draft. False when the worker is
        gone: it died while the pick was computed, which is no pick fault."""
        if isinstance(event, PickRequest):
            return self._answered(event, worker)
        log(f"ERROR worker abandoned draft {event.draft_id}: {event.reason} — not recorded")
        self._forget(event.draft_id)
        self._register_fault()
        return True

    def _answered(self, request: PickRequest, worker: DraftWorker) -> bool:
        try:
            card = self._agents.pick(request)
        except PickFault as exc:
            log(
                f"ERROR pick fault on draft {request.draft_id} seat {request.seat} "
                f"(pack {request.pack_number} pick {request.pick_number}): {exc} "
                "— draft abandoned, not recorded"
            )
            self._forget(request.draft_id)
            self._register_fault()
            return worker.abort(request)
        if worker.answer(request, card):
            return True
        self._forget(request.draft_id)
        return False

    def _forget(self, draft_id: str) -> None:
        if self._agents is not None:
            self._agents.reset_draft(draft_id)

    def _register_fault(self) -> None:
        self._consecutive_faults += 1
        if self._consecutive_faults >= self._max_consecutive_faults:
            raise MaxConsecutiveFaultsError(
                f"{self._consecutive_faults} consecutive pick-fault-abandoned "
                f"drafts (--max-consecutive-faults="
                f"{self._max_consecutive_faults}); aborting run"
            )
