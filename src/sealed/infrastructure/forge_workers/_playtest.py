"""PlaytestConnector: the Java processes of a scorer playtest, and the pool
generator that opens its pools."""

from __future__ import annotations

from pathlib import Path

from price_predictor.infrastructure import jvm_processes
from sealed.infrastructure.forge_workers._playtest_workers import (
    outcome_file_path,
    poll_until_done,
    spawn_workers,
)


class PlaytestConnector:
    """Runs the forge-connector's one-shot workers (pool generation, the
    forge-best deck builder) and a playtest's match workers.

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

    def launch_workers(
        self,
        split_files: list[Path],
        best_of: int = 3,
        idle_timeout_s: float = 300.0,
        poll_interval_s: float = 10.0,
    ) -> list[Path]:
        """Launch Java workers in parallel and wait for completion.

        Watchdog: each worker is polled every ``poll_interval_s`` seconds.
        If a worker has not appended a new outcome line for ``idle_timeout_s``
        seconds, or if it exits with a non-zero code before finishing all
        matches, it is killed and restarted on the same matches file.
        ``PlaytestMatchPlayer`` skips already-completed matches based on
        the outcomes file line count, so a restart resumes where the
        previous attempt left off.

        Returns outcome file paths in the same order as ``split_files``.
        """
        outcome_files = [outcome_file_path(f) for f in split_files]

        workers = spawn_workers(
            split_files, outcome_files, best_of=best_of,
        )
        try:
            poll_until_done(
                workers,
                best_of=best_of,
                idle_timeout_s=idle_timeout_s,
                poll_interval_s=poll_interval_s,
            )
        finally:
            for w in workers:
                try:
                    w.log_file.close()
                except Exception:
                    pass

        return outcome_files
