"""Unit tests for the playtest connector: pool generation, the forge-best deck
builder and the round robin."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sealed.infrastructure.forge_workers import PlaytestConnector
from tests.unit.fake_process import FakeProcess

#: Where the connector's one-shot workers are run.
RUN_FORGE_WORKER = "price_predictor.infrastructure.jvm_processes.run_forge_worker"


@pytest.fixture
def stub_classpath():
    """Stub the Forge classpath the workers' commands carry."""
    with patch(
        "price_predictor.infrastructure.forge_classpath.build_forge_classpath",
        return_value="fake-classpath",
    ):
        yield


_TWO_DECKS_A_SIDE = ([["a0", "x"], ["a1"]], [["b0"], ["b1"]])


@pytest.fixture
def workers(monkeypatch, stub_classpath) -> list[list[str]]:
    """The command of each worker started. A worker appends the outcome its
    matches file asks for: ``2;1`` to A deck a0, ``0;2`` to any other."""
    commands: list[list[str]] = []

    def start(command, **_kwargs):
        commands.append(command)
        (matches,) = [
            Path(arg.partition("=")[2]) for arg in command if arg.startswith("-Dmatches.file=")]
        outcomes = Path(f"{matches}-outcomes.txt")
        done = len(outcomes.read_text().splitlines()) if outcomes.exists() else 0
        rows = [row for row in matches.read_text().splitlines() if row][done:]
        if rows:
            with outcomes.open("a") as out:
                out.writelines("2;1\n" if row.startswith("a0") else "0;2\n" for row in rows)
        return FakeProcess()

    monkeypatch.setattr("subprocess.Popen", start)
    return commands


def _wins(grid) -> list[list[tuple[int, int]]]:
    return [[(outcome.wins_a, outcome.wins_b) for outcome in row] for row in grid]


class TestRoundRobin:
    def test_the_matches_are_shared_out_in_row_major_order(self, tmp_path):
        PlaytestConnector().lay_out_round_robin(tmp_path, _TWO_DECKS_A_SIDE, 3)
        assert {path.name: path.read_text() for path in tmp_path.iterdir()} == {
            "playtest-matches-0.txt": "a0|x;b0\na0|x;b1\n",
            "playtest-matches-1.txt": "a1;b0\n",
            "playtest-matches-2.txt": "a1;b1\n",
        }

    @pytest.mark.parametrize("shares", [1, 3, 12])
    def test_each_outcome_is_credited_to_the_decks_that_played(self, tmp_path, workers, shares):
        """With more workers than matches, some have none and leave no outcomes
        file; past ten, the files' names no longer sort in their order."""
        connector = PlaytestConnector()
        connector.lay_out_round_robin(tmp_path, _TWO_DECKS_A_SIDE, shares)
        grid = connector.play_round_robin(tmp_path, 3)
        assert _wins(grid) == [[(2, 1), (2, 1)], [(0, 2), (0, 2)]]
        assert len(workers) == shares

    def test_a_resumed_round_robin_keeps_the_outcomes_it_has(self, tmp_path, workers, capsys):
        connector = PlaytestConnector()
        connector.lay_out_round_robin(tmp_path, _TWO_DECKS_A_SIDE, 2)
        (tmp_path / "playtest-matches-0.txt-outcomes.txt").write_text("1;2\n")
        grid = connector.play_round_robin(tmp_path, 3, resume=True)
        assert _wins(grid) == [[(1, 2), (2, 1)], [(0, 2), (0, 2)]]
        assert capsys.readouterr().out.splitlines()[:2] == [
            f"Resuming from {tmp_path}: 2 worker shard(s), 2x2 round-robin (4 matches total)",
            "Launching 2 workers (best-of-3)...",
        ]

    def test_laying_out_clears_the_round_robin_played_there_before(self, tmp_path, workers):
        """A worker skips as many matches as its outcomes file has lines: kept,
        the old decks' outcomes would be credited to the new ones."""
        connector = PlaytestConnector()
        losers = [["l0"], ["l1"], ["l2"]]
        connector.lay_out_round_robin(tmp_path, (losers, losers), 5)
        connector.play_round_robin(tmp_path, 3)
        (tmp_path / "decks-scorer.txt").write_text("kept")

        connector.lay_out_round_robin(tmp_path, _TWO_DECKS_A_SIDE, 2)
        assert sorted(path.name for path in tmp_path.glob("*.txt")) == [
            "decks-scorer.txt", "playtest-matches-0.txt", "playtest-matches-1.txt"]
        grid = connector.play_round_robin(tmp_path, 3)
        assert _wins(grid) == [[(2, 1), (2, 1)], [(0, 2), (0, 2)]]

    def test_a_worker_is_told_its_matches_file_and_the_best_of(self, tmp_path, workers):
        connector = PlaytestConnector()
        connector.lay_out_round_robin(tmp_path, _TWO_DECKS_A_SIDE, 1)
        connector.play_round_robin(tmp_path, 5)
        (command,) = workers
        assert command[0] == "java"
        assert command[-1] == "com.pricepredictor.connector.PlaytestWorkerMain"
        assert f"-Dmatches.file={tmp_path / 'playtest-matches-0.txt'}" in command
        assert "-Dbest.of=5" in command

    def test_a_directory_without_matches_is_refused(self, tmp_path):
        with pytest.raises(RuntimeError, match=r"--resume: no playtest-matches-\*\.txt files in"):
            PlaytestConnector().play_round_robin(tmp_path, 3, resume=True)

    def test_part_of_a_round_robin_is_refused(self, tmp_path):
        (tmp_path / "playtest-matches-0.txt").write_text("a;b\na;c\na;d\n")
        with pytest.raises(RuntimeError, match="total 3 rows, which is not a perfect square"):
            PlaytestConnector().play_round_robin(tmp_path, 3, resume=True)


class TestDeckBuilderCommand:
    def test_calls_run_forge_worker_with_correct_main_class(self, stub_classpath):
        connector = PlaytestConnector()
        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stdout = "X|Y\n"
        fake_result.stderr = ""
        with patch(
            RUN_FORGE_WORKER,
            return_value=fake_result,
        ) as mock:
            connector.build_forge_best_decks([["Card"]])
        mock.assert_called_once()
        assert mock.call_args[0][0] == (
            "com.pricepredictor.connector.DeckBuilderMain"
        )


class TestBuildForgeDecks:
    def test_parses_stdout_into_decks(self, stub_classpath):
        """build_forge_best_decks splits stdout lines into lists of card names."""
        connector = PlaytestConnector()
        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stdout = "CardA|CardB|CardC\nCardD|CardE|CardF\n"
        fake_result.stderr = ""

        with patch(
            RUN_FORGE_WORKER,
            return_value=fake_result,
        ):
            decks = connector.build_forge_best_decks([["CardA", "CardB"], ["CardD", "CardE"]])

        assert len(decks) == 2
        assert decks[0] == ["CardA", "CardB", "CardC"]
        assert decks[1] == ["CardD", "CardE", "CardF"]

    def test_raises_on_nonzero_exit(self, stub_classpath):
        """build_forge_best_decks raises RuntimeError if DeckBuilderMain fails."""
        connector = PlaytestConnector()
        fake_result = MagicMock()
        fake_result.returncode = 1
        fake_result.stdout = ""
        fake_result.stderr = "fatal error"

        with patch(
            RUN_FORGE_WORKER,
            return_value=fake_result,
        ):
            with pytest.raises(RuntimeError, match="DeckBuilderMain failed"):
                connector.build_forge_best_decks([["CardA"]])

    def test_raises_when_deck_count_differs_from_pool_count(self, stub_classpath):
        """A deck per pool is the contract: one deck for two pools raises
        rather than pairing a deck with another pool."""
        connector = PlaytestConnector()
        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stdout = "CardA|CardB\n"
        fake_result.stderr = ""

        with patch(
            RUN_FORGE_WORKER,
            return_value=fake_result,
        ):
            with pytest.raises(RuntimeError, match="1 decks for 2 pools"):
                connector.build_forge_best_decks([["CardA"], ["CardD"]])

    def test_stdin_is_pipe_separated_pools(self, stub_classpath):
        """build_forge_best_decks sends each pool as a pipe-separated line on stdin."""
        connector = PlaytestConnector()
        fake_result = MagicMock()
        fake_result.returncode = 0
        fake_result.stdout = "X|Y\n"
        fake_result.stderr = ""

        with patch(
            RUN_FORGE_WORKER,
            return_value=fake_result,
        ) as mock_run:
            connector.build_forge_best_decks([["Card A", "Card B"]])

        stdin_text = mock_run.call_args.kwargs["input_text"]
        assert "Card A|Card B" in stdin_text


class TestPoolGenerationErrorPropagation:
    def test_non_zero_exit_code_raises_runtime_error(self, tmp_path):
        connector = PlaytestConnector()
        mock_result = MagicMock()
        mock_result.returncode = 1

        with patch(RUN_FORGE_WORKER, return_value=mock_result):
            with pytest.raises(RuntimeError):
                connector.generate_pools("RVR", 10, tmp_path / "pools")

    def test_exit_code_zero_does_not_raise(self, tmp_path):
        connector = PlaytestConnector()
        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=mock_result):
            connector.generate_pools("RVR", 10, tmp_path / "pools")

    @pytest.mark.parametrize("made_before", [False, True])
    def test_the_output_directory_is_there_when_the_worker_starts(self, tmp_path, made_before):
        pools_path = tmp_path / "sealed" / "pools" / "RVR"
        if made_before:
            pools_path.mkdir(parents=True)
        existed = []

        def worker(*_args, **_kwargs):
            existed.append(pools_path.is_dir())
            return MagicMock(returncode=0)

        with patch(RUN_FORGE_WORKER, side_effect=worker):
            PlaytestConnector().generate_pools("RVR", 10, pools_path)

        assert existed == [True]

    def test_java_not_found_raises_file_not_found(self, tmp_path):
        connector = PlaytestConnector()

        with patch(RUN_FORGE_WORKER, side_effect=FileNotFoundError("java not found")):
            with pytest.raises(FileNotFoundError):
                connector.generate_pools("RVR", 10, tmp_path / "pools")

    def test_command_includes_pool_main_and_args(self, tmp_path):
        connector = PlaytestConnector()
        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=mock_result) as mock_run:
            connector.generate_pools("RVR", 10, tmp_path / "pools")

        assert mock_run.call_args[0][0] == (
            "com.pricepredictor.connector.PoolMain"
        )
        args = mock_run.call_args.kwargs["main_args"]
        assert "--set" in args and "RVR" in args
        assert "--size" in args and "10" in args

    def test_set_code_none_omits_set_argument(self, tmp_path):
        connector = PlaytestConnector()
        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=mock_result) as mock_run:
            connector.generate_pools(None, 10, tmp_path / "pools")

        args = mock_run.call_args.kwargs["main_args"]
        assert "--set" not in args
        assert "--size" in args and "10" in args
        assert "--pools-path" in args
        assert "--one-random-set" not in args

    def test_one_random_set_reaches_the_worker(self, tmp_path):
        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=mock_result) as mock_run:
            PlaytestConnector().generate_pools(None, 10, tmp_path / "pools", one_random_set=True)

        args = mock_run.call_args.kwargs["main_args"]
        assert "--one-random-set" in args
        assert "--set" not in args


class TestDepletedPools:
    """`--exclude-cards` reaches the JVM, and stays absent without it.

    A depleted pool is how the effect model's training corpus avoids holding
    excluded cards. The flag going missing is silent from this side: pools
    generate fine, and the cost only shows up hours later as a training corpus
    whose games are nearly all tainted.
    """

    def test_the_exclusion_file_reaches_the_worker(self, tmp_path):
        listed = tmp_path / "holdout-cards.txt"
        connector = PlaytestConnector(exclude_cards=listed)
        result = MagicMock()
        result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=result) as run:
            connector.generate_pools("RVR", 10, tmp_path / "pools")

        args = run.call_args.kwargs["main_args"]
        assert "--exclude-cards" in args
        assert args[args.index("--exclude-cards") + 1] == str(listed)

    def test_an_ordinary_run_passes_no_exclusion(self, tmp_path):
        connector = PlaytestConnector()
        result = MagicMock()
        result.returncode = 0

        with patch(RUN_FORGE_WORKER, return_value=result) as run:
            connector.generate_pools("RVR", 10, tmp_path / "pools")

        assert "--exclude-cards" not in run.call_args.kwargs["main_args"]
