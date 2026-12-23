"""``play-draft-games`` over a pool that plays no Forge: the rows counted, when it stops,
and the pod table it leaves nowhere."""

from __future__ import annotations

from pathlib import Path

import pytest

from draft.application.play_draft_games import (
    PlayDraftGamesConfig,
    _format_elapsed,
    play_draft_games,
)
from draft.infrastructure.draft_game_worker import PodTable
from tests.unit.draft.pods import pod


class _Pool:
    """A pool whose workers add ``rows`` matches, one by one, unless told to stop."""

    rows = 5
    interrupted = False
    error: type[BaseException] | None = None

    def __init__(self, *, worker_count, spawn_worker, output_path, options) -> None:
        self.worker_count = worker_count
        self._spawn_worker = spawn_worker
        self._output = output_path
        self._should_stop = options.should_stop
        type(self).last = self

    def output_line_count(self) -> int:
        return len(self._output.read_text().splitlines()) if self._output.exists() else 0

    def run(self) -> None:
        self.launch = self._spawn_worker(0)
        self.pods = self.launch.pods_file.read_text()
        if self.error is not None:
            raise self.error
        for _ in range(self.rows):
            with open(self._output, "a") as out:
                out.write("row\n")
            if self._should_stop is not None and self._should_stop(self.output_line_count()):
                return


@pytest.fixture
def pool(monkeypatch) -> type[_Pool]:
    pool = type("_ThisPool", (_Pool,), {})
    games = "draft.application.play_draft_games"
    monkeypatch.setattr(f"{games}.ForgeWorkerPool", pool)
    monkeypatch.setattr(f"{games}.start_draft_game_worker", lambda launch: launch)
    return pool


def _play(tmp_path: Path, pods: PodTable | None = None, **fields):
    return play_draft_games(
        PlayDraftGamesConfig(output_path=tmp_path / "games.txt", **fields),
        pods or PodTable.of([pod("gen4", "gen1")]))


def test_only_the_rows_this_run_adds_count_towards_the_target(pool, tmp_path):
    (tmp_path / "games.txt").write_text("old\nold\nold\n")
    assert _play(tmp_path, n_pairings=2).matches_played == 2
    assert (tmp_path / "games.txt").read_text().count("row") == 2


def test_without_a_target_the_workers_play_on(pool, tmp_path):
    assert _play(tmp_path).matches_played == 5


def test_the_workers_are_started_as_configured(pool, tmp_path):
    _play(tmp_path, workers=4, best_of=5, include_mirrors=True)
    assert pool.last.worker_count == 4
    launch = pool.last.launch
    assert (launch.output_file, launch.best_of, launch.include_mirrors) == (
        tmp_path / "games.txt", 5, True)
    assert pool.last.pods.splitlines() == ["d1;BLB;gen4;deck;deck0", "d1;BLB;gen1;deck;deck1"]


def test_the_pod_table_is_deleted_at_the_end(pool, tmp_path):
    _play(tmp_path)
    assert not pool.last.launch.pods_file.exists()


def test_the_pod_table_is_deleted_when_the_run_breaks_off(pool, tmp_path):
    pool.error = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        _play(tmp_path)
    assert not pool.last.launch.pods_file.exists()


def test_the_run_reports_the_table_and_a_summary(pool, tmp_path, capsys):
    pool.interrupted = True
    summary = _play(tmp_path, PodTable.of([pod("forge-full", "gen1")], 1.0))
    assert summary.interrupted
    out = capsys.readouterr().out
    assert "Pod table: 2 drafters -> " in out
    assert "Forge-native: 1 of 1 forge-full drafters diverted to forge-native" in out
    assert "matches played   5\nelapsed          0m 00s\noutput " in out


@pytest.mark.parametrize(("seconds", "text"), [
    (0, "0m 00s"), (65, "1m 05s"), (2292, "38m 12s"), (3723, "1h 02m 03s"),
])
def test_durations(seconds, text):
    assert _format_elapsed(seconds) == text
