"""One running worker: its events, the answers to its pick requests, and its end."""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Iterator

from draft.infrastructure.draft_worker._events import (
    Abandoned,
    DraftTranscript,
    PickRequest,
    parse_event,
)
from forge_runner.jvm import kill_process_tree

_PICK_RESPONSE = "<<DRAFT-PICK-RESPONSE>>"


class DraftWorker:
    """A worker drafting pod after pod until it is stopped.

    It asks for one pick at a time and waits for the answer, so a caller that stops
    reading its events holds it at its next request.
    """

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self._process = process

    def events(
        self, stop: threading.Event | None = None,
    ) -> Iterator[DraftTranscript | PickRequest | Abandoned]:
        """What the worker reports, until its output ends or ``stop`` is set, which is
        looked at on every line it prints. Raises :class:`MalformedPickRequest` for a
        request that cannot be answered."""
        for line in self._process.stdout:
            if stop is not None and stop.is_set():
                return
            event = parse_event(line)
            if event is not None:
                yield event

    def answer(self, request: PickRequest, card: str) -> bool:
        """The drafter takes ``card``. False when the worker is gone."""
        return self._respond(request, {"pick": card})

    def abort(self, request: PickRequest) -> bool:
        """No card can be named: the worker drops the draft. False when it is gone."""
        return self._respond(request, {"abort": True})

    def _respond(self, request: PickRequest, response: dict[str, str | bool]) -> bool:
        payload = {
            "draft_id": request.draft_id, "seat": request.seat,
            "pack_number": request.pack_number, "pick_number": request.pick_number,
        } | response
        try:
            self._process.stdin.write(
                _PICK_RESPONSE + json.dumps(payload, separators=(",", ":")) + "\n")
            self._process.stdin.flush()
        except OSError:
            return False
        return True

    def stop(self) -> None:
        """End the worker and every process it started."""
        kill_process_tree(self._process)

    @property
    def returncode(self) -> int | None:
        """Its exit code, ``None`` while it runs."""
        return self._process.poll()
