"""Scorer playtest use case: from each fresh sealed pool, deck search with the
scorer builds one deck and forge-best another, and every scorer deck plays
every forge-best deck."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from sealed.application.deck_assembly import (
    assemble_full_deck,
    load_pool_embeddings,
)
from sealed.application.deck_building import format_decks_for_display, score_decks
from sealed.domain.deck_scorer import DeckScorer
from sealed.domain.deck_search import NONLAND_DECK_SIZE, DeckSearch
from sealed.domain.playtest_results import PlaytestResults, aggregate_results
from sealed.domain.round_robin_scheduling import row_major_pairings, split_evenly
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_scorer
from sealed.infrastructure.corpus_files import read_pools
from sealed.infrastructure.forge_workers import PlaytestConnector


@dataclass
class ScorerPlaytestConfig:
    checkpoint: Path
    cards_path: Path
    pools: int = 12
    best_of: int = 3
    workers: int = 4
    work_dir: Path | None = None
    set_code: str | None = None
    resume: bool = False
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None


class ScorerPlaytestUseCase:
    """Scorer playtest: build N scorer decks (A) and N forge-best decks (B), play N² matches."""

    def execute(self, config: ScorerPlaytestConfig) -> PlaytestResults:
        work_dir = self._prepare_work_dir(config.work_dir)
        playtest_connector = PlaytestConnector()

        if config.resume:
            worker_files = _discover_worker_files(work_dir)
            if not worker_files:
                raise RuntimeError(
                    f"--resume: no playtest-matches-*.txt files in {work_dir}"
                )
            n = _infer_n_pools(worker_files)
            print(
                f"Resuming from {work_dir}: {len(worker_files)} worker shard(s),"
                f" {n}x{n} round-robin ({n * n} matches total)"
            )
        else:
            model = self._load_model(config.checkpoint)
            locator = ConvertedCards(
                config.cards_path, card_embeddings_path=config.card_embeddings_path,
            )

            pools = self._generate_pools(config.pools, work_dir, config.set_code)

            deck_pairs = build_deck_pairs(model, pools, locator, playtest_connector)
            self._dump_decks(work_dir, model, deck_pairs, locator)
            a_decks, b_decks = deck_pairs

            n = len(a_decks)
            print(f"Writing {n}² = {n * n} round-robin match pairings...")
            worker_files = write_round_robin_matches(
                a_decks, b_decks, config.workers, work_dir,
            )

        print(f"Launching {len(worker_files)} workers (best-of-{config.best_of})...")
        outcome_files = playtest_connector.launch_workers(
            worker_files, best_of=config.best_of,
        )

        result = aggregate_results(outcome_files, n_pools=n)
        print(result.format_report())
        return result

    def _load_model(self, checkpoint_path: Path) -> DeckScorer:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_scorer(checkpoint_path, device)
        print(f"Scorer model on device: {device}")
        return model

    def _prepare_work_dir(self, work_dir: Path | None) -> Path:
        if work_dir:
            path = Path(work_dir)
        else:
            path = Path(tempfile.mkdtemp(prefix="playtest_"))
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _generate_pools(
        self, n_pools: int, work_dir: Path, set_code: str | None,
    ) -> list[list[str]]:
        """Open ``n_pools`` pools of ``set_code``, or of one sealed-legal set
        the Java worker draws when None, and name the set they came from."""
        pools_path = work_dir / "pools"
        print(f"Generating pools from set: {set_code or 'one random sealed-legal set'}")
        PlaytestConnector().generate_pools(
            set_code, n_pools, pools_path, one_random_set=set_code is None,
        )
        pools = read_pools(pools_path / "pools.txt")
        print(f"Pools opened from set: {', '.join(sorted({pool.set_code for pool in pools}))}")
        return [pool.cards for pool in pools]

    def _dump_decks(
        self,
        work_dir: Path,
        model: DeckScorer,
        deck_pairs: tuple[list[list[str]], list[list[str]]],
        locator: ConvertedCards,
    ) -> None:
        """Write the scorer decks (A) and the forge-best decks (B), each deck
        with its score, beside the matches."""
        a_decks, b_decks = deck_pairs
        a_scores = score_decks(model, a_decks, locator)
        b_scores = score_decks(model, b_decks, locator)
        for name, decks, scores in (
            ("decks-scorer.txt", a_decks, a_scores),
            ("decks-forge-best.txt", b_decks, b_scores),
        ):
            (work_dir / name).write_text(
                format_decks_for_display(decks, locator, scores), encoding="utf-8",
            )


def build_deck_pairs(
    model: DeckScorer,
    pools: list[list[str]],
    locator: ConvertedCards,
    playtest_connector: PlaytestConnector,
) -> tuple[list[list[str]], list[list[str]]]:
    """Build a scorer deck (A) and a forge-best deck (B) for every usable pool.

    Which pools are usable is decided before either side builds, so the
    i-th A-deck and the i-th B-deck always come from the same pool: a pool
    delta compares the two decks of one pool.
    """
    usable = _usable_pools(pools, locator)
    skipped = len(pools) - len(usable)
    if skipped:
        print(
            f"Skipping {skipped} of {len(pools)} pools with fewer than"
            f" {NONLAND_DECK_SIZE} embedded cards"
        )

    print(f"Building {len(usable)} scorer decks (A)...")
    a_decks = _build_a_decks(model, usable, locator)

    print(f"Building {len(usable)} forge-best decks (B)...")
    b_decks = playtest_connector.build_forge_best_decks(usable)
    return a_decks, b_decks


def _usable_pools(
    pools: list[list[str]], locator: ConvertedCards,
) -> list[list[str]]:
    """The pools with at least ``NONLAND_DECK_SIZE`` embedded cards, in order."""
    return [
        pool for pool in pools
        if len(load_pool_embeddings(pool, locator)[1]) >= NONLAND_DECK_SIZE
    ]


def _build_a_decks(
    model: DeckScorer,
    pools: list[list[str]],
    locator: ConvertedCards,
) -> list[list[str]]:
    """Build one 40-card scorer deck per pool via deck search.

    Every pool must be usable (``_usable_pools``)."""
    a_decks = []
    for pool_names in pools:
        pool_embeddings, valid_names = load_pool_embeddings(pool_names, locator)
        picked_cards = DeckSearch(model, pool_embeddings).build(valid_names)
        a_decks.append(assemble_full_deck(picked_cards, locator))
    return a_decks


def write_round_robin_matches(
    a_decks: list[list[str]],
    b_decks: list[list[str]],
    n_workers: int,
    work_dir: Path,
) -> list[Path]:
    """Write N² match lines split into per-worker files (row-major A-vs-B order)."""
    lines = [
        "|".join(a) + ";" + "|".join(b)
        for a, b in row_major_pairings(a_decks, b_decks)
    ]
    worker_files: list[Path] = []
    for i, chunk in enumerate(split_evenly(lines, n_workers)):
        worker_file = work_dir / f"playtest-matches-{i}.txt"
        worker_file.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        worker_files.append(worker_file)
    return worker_files


_WORKER_FILE_RE = re.compile(r"^playtest-matches-(\d+)\.txt$")


def _discover_worker_files(work_dir: Path) -> list[Path]:
    """Return `playtest-matches-*.txt` shards in numeric order."""
    matched: list[tuple[int, Path]] = []
    for path in work_dir.iterdir():
        m = _WORKER_FILE_RE.match(path.name)
        if m and path.is_file():
            matched.append((int(m.group(1)), path))
    matched.sort()
    return [p for _, p in matched]


def _infer_n_pools(worker_files: list[Path]) -> int:
    """Infer the pool count N from the total match-line count (N² rows)."""
    total = 0
    for f in worker_files:
        with f.open("r", encoding="utf-8") as fh:
            total += sum(1 for line in fh if line.strip())
    n = int(round(total ** 0.5))
    if n * n != total:
        raise RuntimeError(
            f"--resume: match files total {total} rows, which is not a perfect"
            f" square (cannot infer the pool count)"
        )
    return n
