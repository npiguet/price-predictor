"""What a running worker reports, what it is answered, and how it is ended."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from draft.domain.draft_record import Booster
from draft.infrastructure.draft_worker import (
    Abandoned,
    DraftTranscript,
    DraftWorker,
    MalformedPickRequest,
    PickRequest,
)
from forge_runner import jvm

_REQUEST = PickRequest(
    draft_id="d1", seat=3, agent="draft-agent", pod_size=8, pack_number=1, pick_number=5,
    set_code="BLB", pack=["Card A", "Card B"],
)


def _request_line(**fields) -> str:
    return "<<DRAFT-PICK-REQUEST>>" + json.dumps(vars(_REQUEST) | fields) + "\n"


class _Process:
    """A worker process that has printed ``lines``; its stdin is closed when ``dead``."""

    def __init__(self, *lines: str, dead: bool = False) -> None:
        self.stdout = iter(lines)
        self.received: list[str] = []
        self.stdin = SimpleNamespace(write=self._write, flush=lambda: None)
        self._dead = dead

    def _write(self, text: str) -> None:
        if self._dead:
            raise BrokenPipeError("the worker is gone")
        self.received.append(text)


def _events(*lines: str) -> list:
    return list(DraftWorker(_Process(*lines)).events())


def test_forge_s_own_output_is_no_event():
    assert _events("Forge: initializing...\n", '{"draft_id":"d1"}\n') == []


def test_a_transcript_gives_every_drafter_s_pool():
    [transcript] = _events("<<DRAFT-EVENT-JSON>>" + json.dumps({
        "draft_id": "d1",
        "boosters": [{"set_code": "BLB", "picks": ["A", "B"]},
                     {"set_code": "BLB", "picks": ["C", "D"]}],
        "drafters": [{"agent": "forge-full"}, {"agent": "forge-r30"}],
    }) + "\n")
    assert transcript.draft_id == "d1"
    assert transcript.agents == ["forge-full", "forge-r30"]
    assert transcript.boosters == [Booster("BLB", ["A", "B"]), Booster("BLB", ["C", "D"])]
    assert transcript.draft_pools() == [["A", "D"], ["C", "B"]]


def test_a_transcript_that_is_no_json_object_is_dropped():
    assert _events("<<DRAFT-EVENT-JSON>>{not json\n", "<<DRAFT-EVENT-JSON>>[1]\n") == []


def test_a_malformed_transcript_fails_where_it_is_read():
    [transcript] = _events('<<DRAFT-EVENT-JSON>>{"draft_id": "d1"}\n')
    assert isinstance(transcript, DraftTranscript)
    with pytest.raises(KeyError):
        transcript.draft_pools()


def test_an_abandoned_draft_is_reported_with_its_reason():
    assert _events('<<DRAFT-ABANDONED>>{"draft_id":"d1","reason":"mismatch"}\n') == [
        Abandoned("d1", "mismatch")]


def test_a_pick_request_is_read():
    assert _events(_request_line()) == [_REQUEST]


@pytest.mark.parametrize("line", [
    _request_line(pod_size=4), _request_line(pack_number=0), _request_line(pack_number=4),
    _request_line(pick_number=0), _request_line(pack=[]), _request_line(seat="x"),
    "<<DRAFT-PICK-REQUEST>>{}\n", "<<DRAFT-PICK-REQUEST>>{not json\n",
])
def test_a_request_that_cannot_be_answered_is_refused(line):
    with pytest.raises(MalformedPickRequest):
        _events(line)


def test_a_stop_is_seen_on_the_next_line_whatever_it_is():
    stop, printed = threading.Event(), []

    def lines():
        for line in (_request_line(), "Forge noise\n", "more noise\n"):
            printed.append(line)
            yield line

    process = _Process()
    process.stdout = lines()
    events = DraftWorker(process).events(stop)
    next(events)
    stop.set()
    assert list(events) == []
    assert len(printed) == 2


def test_the_answers_name_the_request_they_are_for():
    process = _Process()
    worker = DraftWorker(process)
    assert worker.answer(_REQUEST, "Card B")
    assert worker.abort(_REQUEST)
    where = '"draft_id":"d1","seat":3,"pack_number":1,"pick_number":5'
    assert process.received == [
        "<<DRAFT-PICK-RESPONSE>>{" + where + ',"pick":"Card B"}\n',
        "<<DRAFT-PICK-RESPONSE>>{" + where + ',"abort":true}\n',
    ]


def test_a_dead_worker_cannot_be_answered():
    worker = DraftWorker(_Process(dead=True))
    assert not worker.answer(_REQUEST, "Card B")
    assert not worker.abort(_REQUEST)


def test_stopping_ends_its_process_tree(monkeypatch):
    killed: list[object] = []
    monkeypatch.setattr(jvm, "kill_process_tree", killed.append)
    process = _Process()
    DraftWorker(process).stop()
    assert killed == [process]
