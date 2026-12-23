"""A draft worker with no process behind it."""

from __future__ import annotations

from collections.abc import Iterable

from draft.infrastructure.draft_worker import DraftTranscript


class FakeDraftWorker:
    """Reports ``events``, one that is an exception being raised; keeps what it is
    answered: ``(draft id, card)``, the card ``None`` for an abort. A ``dead`` one can no
    longer be answered."""

    returncode = 1

    def __init__(self, events: Iterable, *, dead: bool = False) -> None:
        self.unread = iter(events)
        self.answers: list[tuple[str, str | None]] = []
        self.stopped = False
        self._dead = dead

    def events(self, stop=None):
        for event in self.unread:
            if stop is not None and stop.is_set():
                return
            if isinstance(event, Exception):
                raise event
            yield event

    def answer(self, request, card) -> bool:
        if not self._dead:
            self.answers.append((request.draft_id, card))
        return not self._dead

    def abort(self, request) -> bool:
        return self.answer(request, None)

    def stop(self) -> None:
        self.stopped = True


def transcript(draft_id: str, agents: tuple[str, ...] = ("forge-full",) * 2) -> DraftTranscript:
    """A finished draft of one two-card booster per drafter."""
    return DraftTranscript({
        "draft_id": draft_id,
        "boosters": [{"set_code": "BLB", "picks": [f"{seat}a", f"{seat}b"]}
                     for seat in range(len(agents))],
        "drafters": [{"agent": agent} for agent in agents],
    })
