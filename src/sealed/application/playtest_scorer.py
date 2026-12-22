"""The scorer playtest: the scorer's decks against the forge-best decks of fresh
pools, every deck of one side against every deck of the other.

Hides the order of the steps, how the two sides stay paired pool by pool, and
the decks files and report a playtest leaves.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from sealed.application.deck_building import Builder, format_decks_for_display, score_decks
from sealed.domain.deck_search import NONLAND_DECK_SIZE
from sealed.domain.playtest_results import PlaytestResults, aggregate_results
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_scorer
from sealed.infrastructure.corpus_files import read_pools
from sealed.infrastructure.forge_workers import PlaytestConnector

__all__ = ["ScorerPlaytestConfig", "run_scorer_playtest"]


@dataclass
class ScorerPlaytestConfig:
    checkpoint: Path
    cards: ConvertedCards
    pools: int = 12
    best_of: int = 3
    workers: int = 4
    work_dir: Path | None = None
    set_code: str | None = None
    resume: bool = False


def run_scorer_playtest(config: ScorerPlaytestConfig) -> PlaytestResults:
    """Build a scorer deck (A) and a forge-best deck (B) from each of N pools,
    play the N² matches and print the results. ``config.resume`` goes on with
    the matches already laid out in ``config.work_dir``."""
    work_dir = config.work_dir or Path(tempfile.mkdtemp(prefix="playtest_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    connector = PlaytestConnector()

    if not config.resume:
        decks = _build_both_sides(config, work_dir, connector)
        n = len(decks[0])
        print(f"Writing {n}² = {n * n} round-robin match pairings...")
        connector.lay_out_round_robin(work_dir, decks, config.workers)

    result = aggregate_results(
        connector.play_round_robin(work_dir, config.best_of, resume=config.resume))
    print(result.format_report())
    return result


def _build_both_sides(
    config: ScorerPlaytestConfig, work_dir: Path, connector: PlaytestConnector,
) -> tuple[list[list[str]], list[list[str]]]:
    """The scorer decks (A) and the forge-best decks (B) of fresh pools, each
    side also written to ``work_dir`` with its scores."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = load_scorer(config.checkpoint, device)
    print(f"Scorer model on device: {device}")

    pools = _open_pools(config, work_dir, connector)
    decks = _build_deck_pairs(Builder.searching(scorer, config.cards), pools, connector)
    for name, side in zip(("decks-scorer.txt", "decks-forge-best.txt"), decks):
        scores = score_decks(scorer, side, config.cards)
        (work_dir / name).write_text(
            format_decks_for_display(side, config.cards, scores), encoding="utf-8")
    return decks


def _open_pools(
    config: ScorerPlaytestConfig, work_dir: Path, connector: PlaytestConnector,
) -> list[list[str]]:
    """Open the pools from the set asked for, or from one sealed-legal set the
    Java worker draws when None, and name the set they came from."""
    set_code = config.set_code
    pools_path = work_dir / "pools"
    print(f"Generating pools from set: {set_code or 'one random sealed-legal set'}")
    connector.generate_pools(
        set_code, config.pools, pools_path, one_random_set=set_code is None,
    )
    pools = read_pools(pools_path / "pools.txt")
    print(f"Pools opened from set: {', '.join(sorted({pool.set_code for pool in pools}))}")
    return [pool.cards for pool in pools]


def _build_deck_pairs(
    builder: Builder, pools: list[list[str]], connector: PlaytestConnector,
) -> tuple[list[list[str]], list[list[str]]]:
    """Build a scorer deck (A) and a forge-best deck (B) for every usable pool.

    Which pools are usable is decided before either side builds, so the
    i-th A-deck and the i-th B-deck always come from the same pool: a pool
    delta compares the two decks of one pool.
    """
    usable = [pool for pool in pools if builder.can_build(pool)]
    skipped = len(pools) - len(usable)
    if skipped:
        print(
            f"Skipping {skipped} of {len(pools)} pools with fewer than"
            f" {NONLAND_DECK_SIZE} embedded cards"
        )

    print(f"Building {len(usable)} scorer decks (A)...")
    a_decks = [deck for deck in map(builder.build, usable) if deck is not None]

    print(f"Building {len(usable)} forge-best decks (B)...")
    return a_decks, connector.build_forge_best_decks(usable)
