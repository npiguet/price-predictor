"""``generate-draft-data``: records are appended until the asked number is on disk."""

from __future__ import annotations

import pytest

from draft.application.generate_draft_data import (
    GenerateDraftDataConfig,
    _command,
    generate_draft_data,
)
from draft.infrastructure.drafts_corpus import read_records
from tests.unit.draft.application.generate_draft_data.live import PoolSizeLabeler, fake_workers
from tests.unit.draft.fake_worker import FakeDraftWorker, transcript


@pytest.fixture(autouse=True)
def _labeler(monkeypatch):
    monkeypatch.setattr(_command, "deck_labeler", lambda *_args: PoolSizeLabeler())


@pytest.fixture
def generate(tmp_path, monkeypatch):
    """Run the command over fake workers: the count it returns and the drafts on disk."""
    corpus = tmp_path / "out" / "drafts.jsonl"

    def run(n_drafts, *workers, **fields):
        fake_workers(monkeypatch, *workers)
        count = generate_draft_data(GenerateDraftDataConfig(
            n_drafts=n_drafts, agent_mix=[("forge-full", 1)], cards_path=tmp_path / "cards",
            scorer_checkpoint=tmp_path / "s.pt", output_path=corpus,
            worker_log_dir=tmp_path / "logs", **fields))
        return count, [record.draft_id for record in read_records(corpus)]

    return run


def _workers(count: int) -> list[FakeDraftWorker]:
    """Workers that each die after two drafts."""
    return [FakeDraftWorker([transcript(f"{n}a"), transcript(f"{n}b")]) for n in range(count)]


def test_dying_workers_are_replaced_until_the_target_is_reached(generate, capsys):
    workers = _workers(3)
    assert generate(5, *workers) == (5, ["0a", "0b", "1a", "1b", "2a"])
    assert all(worker.stopped for worker in workers)
    out = capsys.readouterr().out
    assert "generating 5 more drafts (have 0)" in out
    assert "  1/5 drafts recorded" in out
    assert "Done: 5 records" in out


def test_a_resumed_run_makes_up_the_number_and_a_finished_one_starts_no_worker(
    generate, capsys,
):
    generate(2, *_workers(1))
    assert generate(3, *_workers(1), resume=True) == (3, ["0a", "0b", "0a"])
    capsys.readouterr()
    assert generate(3, resume=True)[0] == 3
    assert "Already have 3 >= 3 records" in capsys.readouterr().out


def test_without_resume_the_drafts_are_added_to_those_there(generate):
    generate(2, *_workers(1))
    assert generate(1, *_workers(1)) == (1, ["0a", "0b", "0a"])


def test_the_worker_drafts_as_the_flags_say(tmp_path, monkeypatch):
    launches = fake_workers(monkeypatch, *_workers(1))
    generate_draft_data(GenerateDraftDataConfig(
        n_drafts=1, agent_mix=[("forge-full", 1)], cards_path=tmp_path, set_code="BLB",
        scorer_checkpoint=tmp_path / "s.pt", output_path=tmp_path / "d.jsonl",
        worker_log_dir=tmp_path / "logs"))
    [launch] = launches
    assert (launch.agent_mix, launch.set_code, launch.log_dir) == (
        [("forge-full", 1)], "BLB", tmp_path / "logs")
    assert launch.external_agents == frozenset()


def test_an_error_while_recording_stops_the_worker(generate, monkeypatch):
    def full(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(_command, "append_record", full)
    worker = FakeDraftWorker([transcript("d1")])
    with pytest.raises(OSError, match="disk full"):
        generate(1, worker)
    assert worker.stopped
