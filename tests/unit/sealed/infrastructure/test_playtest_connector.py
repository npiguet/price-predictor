"""Unit tests for the playtest connector: pool generation, the forge-best deck
builder and the playtest workers' commands."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sealed.infrastructure.forge_workers import PlaytestConnector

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


def _launched(tmp_path: Path, **launch_options) -> tuple[list[str], list[Path]]:
    """The command one playtest worker over ``matches-0.txt`` starts with, and
    the outcome files ``launch_workers`` returns; the worker exits at once."""
    matches = tmp_path / "matches-0.txt"
    with patch("subprocess.Popen") as popen:
        popen.return_value.poll.return_value = 0
        outcome_files = PlaytestConnector().launch_workers([matches], **launch_options)
    return popen.call_args[0][0], outcome_files


class TestWorkerCommandConstruction:
    def test_builds_java_command(self, tmp_path, stub_classpath):
        cmd, _ = _launched(tmp_path)
        assert cmd[0] == "java"
        assert any("matches-0.txt" in str(arg) for arg in cmd)

    def test_correct_main_class(self, tmp_path, stub_classpath):
        cmd, _ = _launched(tmp_path)
        assert "com.pricepredictor.connector.PlaytestWorkerMain" in cmd

    def test_best_of_included_in_command(self, tmp_path, stub_classpath):
        cmd, _ = _launched(tmp_path, best_of=5)
        assert "-Dbest.of=5" in cmd

    def test_default_best_of_is_three(self, tmp_path, stub_classpath):
        cmd, _ = _launched(tmp_path)
        assert "-Dbest.of=3" in cmd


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


class TestOutcomeFilePath:
    def test_each_worker_writes_its_outcomes_beside_its_matches(
        self, tmp_path, stub_classpath,
    ):
        _, outcome_files = _launched(tmp_path)
        assert outcome_files == [tmp_path / "matches-0.txt-outcomes.txt"]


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
