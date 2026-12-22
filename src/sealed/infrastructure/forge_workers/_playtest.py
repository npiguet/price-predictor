"""PlaytestConnector: the pools, the forge-best decks and the round robin of a
scorer playtest, each made by Java workers."""

from __future__ import annotations

from pathlib import Path

from price_predictor.infrastructure import jvm_processes
from sealed.domain.playtest_results import PlaytestOutcome
from sealed.infrastructure.forge_workers._playtest_workers import run_workers
from sealed.infrastructure.forge_workers._round_robin import (
    decks_per_side,
    find_matches_files,
    read_outcomes,
    write_matches,
)


class PlaytestConnector:
    """Runs the forge-connector's one-shot workers (pool generation, the
    forge-best deck builder) and a playtest's round robin, whose whole state is
    the files of its work directory.

    ``exclude_cards`` is an optional newline-delimited file of card names no
    generated booster may contain. A plain file rather than a computed rule,
    so ``sealed`` needs no import of ``effects``, which owns the holdout it
    comes from.

    Its workers start through ``price_predictor.infrastructure.jvm_processes``,
    looked up on that module at each call (a test patches it there).
    """

    def __init__(self, exclude_cards: Path | None = None) -> None:
        self._exclude_cards = exclude_cards

    def generate_pools(
        self,
        set_code: str | None,
        pool_count: int,
        pools_path: Path,
        *,
        one_random_set: bool = False,
    ) -> None:
        """Write ``pool_count`` sealed pools to ``pools_path``/pools.txt with
        Java ``PoolMain``.

        Args:
            set_code: MTG set code (e.g. ``RVR``). When ``None``, the Java
                worker draws a random sealed-legal set per pool.
            pool_count: Number of sealed pools to generate.
            pools_path: Directory where pools.txt will be written, created when absent.
            one_random_set: With no ``set_code``, the worker draws one
                sealed-legal set and opens every pool from it; each pool line
                records which.

        Raises:
            FileNotFoundError: If the JAR is not found or java is not on PATH.
            RuntimeError: If the worker exits with a non-zero code.
        """
        pools_path.mkdir(parents=True, exist_ok=True)
        result = jvm_processes.run_forge_worker(
            "com.pricepredictor.connector.PoolMain",
            main_args=self._pool_args(set_code, pool_count, pools_path, one_random_set),
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"PoolMain exited with code {result.returncode} for set={set_code}"
            )

    def _pool_args(
        self, set_code: str | None, pool_count: int, pools_path: Path, one_random_set: bool,
    ) -> list[str]:
        main_args: list[str] = []
        if set_code is not None:
            main_args.extend(["--set", set_code])
        elif one_random_set:
            main_args.append("--one-random-set")
        main_args.extend(["--size", str(pool_count), "--pools-path", str(pools_path)])
        if self._exclude_cards is not None:
            main_args.extend(["--exclude-cards", str(self._exclude_cards)])
        return main_args

    def build_forge_best_decks(self, pools: list[list[str]]) -> list[list[str]]:
        """Build one forge-best deck per pool using DeckBuilderMain.

        Sends all pools to a single JVM invocation via stdin (one pool per
        line, pipe-separated card names) and reads back one built deck per
        line from stdout. Avoids N separate JVM startups with Forge init.
        The i-th deck is built from the i-th pool; a deck count that differs
        from the pool count breaks that alignment and raises.
        """
        stdin_text = "\n".join("|".join(pool) for pool in pools) + "\n"

        result = jvm_processes.run_forge_worker(
            "com.pricepredictor.connector.DeckBuilderMain",
            input_text=stdin_text,
            run=jvm_processes.OneShotRun(xmx="1200m"),
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"DeckBuilderMain failed (rc={result.returncode}):\n{result.stderr}"
            )

        decks: list[list[str]] = []
        for line in result.stdout.strip().splitlines():
            line = line.strip()
            if line:
                decks.append(line.split("|"))
        if len(decks) != len(pools):
            raise RuntimeError(
                f"DeckBuilderMain returned {len(decks)} decks for"
                f" {len(pools)} pools: decks no longer match their pools"
            )
        return decks

    def lay_out_round_robin(
        self, work_dir: Path, decks: tuple[list[list[str]], list[list[str]]], workers: int,
    ) -> None:
        """Write to ``work_dir`` the matches of every A deck against every B
        deck (``decks`` is the two sides), shared out over ``workers`` workers.
        A round robin already there is deleted, its outcomes included."""
        write_matches(work_dir, decks, workers)

    def play_round_robin(
        self, work_dir: Path, best_of: int, *, resume: bool = False,
    ) -> list[list[PlaytestOutcome]]:
        """Play the round robin laid out in ``work_dir``, one worker per share.

        Matches already played there are not played again, by a worker that
        stalled or failed and was restarted or by a run that is resumed;
        ``resume`` only says so to the reader of the log.

        Returns ``outcome[a][b]``, that of A deck ``a`` against B deck ``b``.

        Raises:
            RuntimeError: If ``work_dir`` holds no round robin, or part of one.
        """
        matches_files = find_matches_files(work_dir)
        if not matches_files:
            raise RuntimeError(f"--resume: no playtest-matches-*.txt files in {work_dir}")
        n = decks_per_side(matches_files)
        if resume:
            print(
                f"Resuming from {work_dir}: {len(matches_files)} worker shard(s),"
                f" {n}x{n} round-robin ({n * n} matches total)"
            )
        print(f"Launching {len(matches_files)} workers (best-of-{best_of})...")
        run_workers(matches_files, best_of)
        return read_outcomes(matches_files, n)
