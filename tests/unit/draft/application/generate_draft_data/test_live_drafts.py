"""The stream of labeled drafts: one resident worker, its picks, its faults and its end."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from draft.application.generate_draft_data import MaxConsecutiveFaultsError
from draft.application.piloted_drafters import PickFault
from draft.infrastructure.draft_worker import Abandoned, MalformedPickRequest, PickRequest
from tests.unit.draft.application.generate_draft_data.live import PoolSizeLabeler, Stream
from tests.unit.draft.fake_worker import FakeDraftWorker, transcript


class _Agents:
    """Pilots ``gen-3``: takes the first card of a pack, or none when it ``fails``."""

    external_labels = frozenset({"gen-3"})

    def __init__(self, *, fails: bool = False) -> None:
        self._fails = fails
        self.forgotten: list[str] = []

    def pick(self, request: PickRequest) -> str:
        if self._fails:
            raise PickFault("no genuine pick")
        return request.pack[0]

    def reset_draft(self, draft_id: str) -> None:
        self.forgotten.append(draft_id)


def _request(draft_id: str) -> PickRequest:
    return PickRequest(
        draft_id=draft_id, seat=0, agent="gen-3", pod_size=8, pack_number=1, pick_number=1,
        set_code="BLB", pack=["A", "B"])


@pytest.fixture
def stream(monkeypatch) -> Stream:
    return Stream(monkeypatch)


# ── the resident worker ──────────────────────────────────────────────────────

def test_the_worker_starts_at_the_first_pull(stream):
    records = stream.of(FakeDraftWorker([transcript("d1")]))
    assert stream.launches == []
    next(records)
    assert len(stream.launches) == 1


def test_a_record_carries_every_drafter_s_labeled_pool(stream):
    record = next(stream.of(FakeDraftWorker([transcript("d1", ("gen-3", "forge-full"))])))
    assert (record.draft_id, record.run_id) == ("d1", stream.drafts.run_id)
    assert record.timestamp
    assert [(d.agent, d.deck, d.deck_score) for d in record.drafters] == [
        ("gen-3", ["0a", "1b"], 2.0), ("forge-full", ["1a", "0b"], 2.0)]
    assert [booster.picks for booster in record.boosters] == [["0a", "0b"], ["1a", "1b"]]


def test_a_pool_without_a_legal_deck_is_recorded_without_a_score(stream):
    stream.labeler = SimpleNamespace(label=lambda pools: [([], None) for _ in pools])
    record = next(stream.of(FakeDraftWorker([transcript("d1")])))
    assert [(d.deck, d.deck_score) for d in record.drafters] == [([], None)] * 2


def test_nothing_is_read_past_a_pulled_record(stream):
    worker = FakeDraftWorker([transcript("d0"), transcript("d1")])
    records = stream.of(worker)
    assert next(records).draft_id == "d0"
    assert not worker.stopped
    assert next(worker.unread).draft_id == "d1"


def test_a_worker_that_ends_is_stopped_and_another_started(stream, capsys):
    workers = [FakeDraftWorker([transcript(f"{n}a"), transcript(f"{n}b")]) for n in range(3)]
    records = stream.of(*workers)
    assert [next(records).draft_id for _ in range(5)] == ["0a", "0b", "1a", "1b", "2a"]
    assert [worker.stopped for worker in workers] == [True, True, False]
    assert "Worker exited (code 1); restarting..." in capsys.readouterr().out


def test_closing_the_stream_stops_the_worker(stream):
    worker = FakeDraftWorker([transcript("d1"), transcript("d2")])
    records = stream.of(worker)
    next(records)
    records.close()
    assert worker.stopped


def test_an_interrupt_ends_the_stream_and_stops_the_worker(stream):
    worker = FakeDraftWorker([transcript("d1"), transcript("d2")])
    records = stream.of(worker)
    next(records)
    assert not stream.drafts.interrupted
    stream.interrupt()
    assert list(records) == []
    assert stream.drafts.interrupted
    assert worker.stopped
    assert len(stream.launches) == 1


def test_a_malformed_transcript_is_skipped_and_the_worker_lives_on(stream, capsys):
    malformed = transcript("bad")
    del malformed._payload["boosters"]
    worker = FakeDraftWorker([malformed, transcript("d1")])
    assert next(stream.of(worker)).draft_id == "d1"
    assert len(stream.launches) == 1
    assert "Skipping unparseable transcript: 'boosters'" in capsys.readouterr().out


def test_a_draft_that_cannot_be_labeled_is_skipped_and_the_worker_lives_on(stream, capsys):
    class _FailsOnce(PoolSizeLabeler):
        failed = False

        def label(self, pools):
            if not self.failed:
                self.failed = True
                raise RuntimeError("no memory")
            return super().label(pools)

    stream.labeler = _FailsOnce()
    worker = FakeDraftWorker([transcript("d1"), transcript("d2")])
    assert next(stream.of(worker)).draft_id == "d2"
    assert len(stream.launches) == 1
    assert "Skipping unparseable transcript: no memory" in capsys.readouterr().out


# ── piloted picks and faults ─────────────────────────────────────────────────

def test_the_worker_is_told_which_agents_are_piloted_and_the_run(stream):
    stream.agents = _Agents()
    next(stream.of(FakeDraftWorker([transcript("d1")])))
    assert stream.launches[0].external_agents == {"gen-3"}
    assert stream.launches[0].run_id == stream.drafts.run_id


def test_a_pick_request_is_answered_by_its_agent(stream):
    stream.agents = _Agents()
    worker = FakeDraftWorker([_request("d1"), transcript("d1")])
    next(stream.of(worker))
    assert worker.answers == [("d1", "A")]
    assert stream.agents.forgotten == ["d1"]


def test_a_pick_fault_abandons_the_draft_and_keeps_the_worker(stream, capsys):
    stream.agents = _Agents(fails=True)
    worker = FakeDraftWorker([_request("bad"), transcript("d1")])
    assert next(stream.of(worker)).draft_id == "d1"
    assert worker.answers == [("bad", None)]
    assert stream.agents.forgotten == ["bad", "d1"]
    assert "ERROR pick fault on draft bad seat 0 (pack 1 pick 1): no genuine pick" in (
        capsys.readouterr().out)


_FAULTS = {
    "a pick fault": lambda: _request("bad"),
    "a draft the worker gave up": lambda: Abandoned("bad", "mismatch"),
}


@pytest.mark.parametrize("fault", _FAULTS)
def test_consecutive_faults_end_the_run_and_stop_the_worker(stream, fault):
    stream.agents = _Agents(fails=True)
    worker = FakeDraftWorker([_FAULTS[fault](), _FAULTS[fault]()])
    with pytest.raises(MaxConsecutiveFaultsError, match="2 consecutive"):
        next(stream.of(worker))
    assert worker.stopped


def test_a_finished_draft_starts_the_count_of_faults_again(stream):
    stream.agents = _Agents()
    gone = Abandoned("bad", "mismatch")
    records = stream.of(FakeDraftWorker([gone, transcript("d1"), gone, transcript("d2")]))
    assert [next(records).draft_id for _ in range(2)] == ["d1", "d2"]
    assert stream.agents.forgotten == ["bad", "d1", "bad", "d2"]


def test_a_malformed_request_is_a_fault_and_restarts_the_worker(stream, capsys):
    stream.agents = _Agents()
    first = FakeDraftWorker([MalformedPickRequest("no pack")])
    second = FakeDraftWorker([MalformedPickRequest("no pack")])
    with pytest.raises(MaxConsecutiveFaultsError):
        next(stream.of(first, second))
    assert first.stopped and second.stopped
    out = capsys.readouterr().out
    assert "ERROR malformed pick request — dropping draft, restarting worker: no pack" in out
    assert "Worker crashed (code 1); restarting..." in out


@pytest.mark.parametrize("pick_fails", [False, True])
def test_a_worker_that_dies_during_a_pick_is_restarted(stream, capsys, pick_fails):
    """Its death is no pick fault; a pick that failed as well still counts as one."""
    stream.agents = _Agents(fails=pick_fails)
    dying = FakeDraftWorker([_request("lost")], dead=True)
    records = stream.of(dying, FakeDraftWorker([Abandoned("b", "mismatch"), transcript("d1")]))
    if pick_fails:
        with pytest.raises(MaxConsecutiveFaultsError):
            next(records)
    else:
        assert next(records).draft_id == "d1"
    assert dying.stopped
    assert stream.agents.forgotten[0] == "lost"
    assert "Worker crashed (code 1); restarting..." in capsys.readouterr().out
