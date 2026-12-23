"""[validate-builder] Whether the deck picker can build the decks of a drafts corpus in
place of the slow deck search (FR-042).

Builds a few hundred drafted pools both ways, scores both decks with the deck scorer and
reports the picker-against-search Spearman rank correlation, which decides, the spread of
the search-minus-picker score gap, and the correlation of two independent deck searches,
the ceiling: how well the search agrees with itself.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from draft.application.progress_log import log
from draft.domain.draft_record import DraftGeometry
from draft.infrastructure.draft_worker import (
    DraftTranscript,
    DraftWorker,
    DraftWorkerLaunch,
    start_draft_worker,
)
from draft.infrastructure.drafts_corpus import read_records
from run_files.torch_training import select_device
from sealed.application.deck_building import Builder, score_decks
from sealed.domain.deck_search import NONLAND_DECK_SIZE
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import load_scorer

__all__ = ["ValidateBuilderConfig", "validate_builder"]


@dataclass(frozen=True)
class _Diagnostic:
    """The three reported numbers (FR-042, SC-007)."""

    picker_vs_search_spearman: float
    gap_median: float            # median of (search score − picker score)
    gap_iqr: float               # IQR of the same gap
    search_vs_search_spearman: float     # reference ceiling
    n_pools: int


def _diagnose(
    picker_scores: list[float],
    search_scores_a: list[float],
    search_scores_b: list[float],
) -> _Diagnostic:
    """Compute the diagnostic from three aligned per-pool score arrays.

    ``search_scores_a`` is the reference deck search (compared against the picker);
    ``search_scores_b`` is a second independent deck search (for the search-vs-search ceiling).
    """
    from scipy.stats import rankdata

    picker = np.asarray(picker_scores, dtype=np.float64)
    search_a = np.asarray(search_scores_a, dtype=np.float64)
    search_b = np.asarray(search_scores_b, dtype=np.float64)
    n = len(picker)

    def _spearman(x: np.ndarray, y: np.ndarray) -> float:
        # Spearman = Pearson on (average-tie) ranks — identical to
        # scipy.stats.spearmanr but with cleanly-typed calls.
        if n < 2:
            return float("nan")
        rx, ry = rankdata(x), rankdata(y)
        if rx.std() == 0 or ry.std() == 0:
            return float("nan")  # constant input -> correlation undefined
        return float(np.corrcoef(rx, ry)[0, 1])

    gap = search_a - picker
    if n:
        q1, med, q3 = np.percentile(gap, [25, 50, 75])
    else:
        q1 = med = q3 = float("nan")

    return _Diagnostic(
        picker_vs_search_spearman=_spearman(picker, search_a),
        gap_median=float(med),
        gap_iqr=float(q3 - q1),
        search_vs_search_spearman=_spearman(search_a, search_b),
        n_pools=n,
    )


def _report(diag: _Diagnostic) -> str:
    """Human-readable summary of the gating numbers."""
    return (
        f"Builder validation over {diag.n_pools} pools:\n"
        f"  picker-vs-search Spearman : {diag.picker_vs_search_spearman:.4f}  (gating)\n"
        f"  search-vs-search Spearman: {diag.search_vs_search_spearman:.4f}  (reference ceiling)\n"
        f"  search-picker score gap  : median={diag.gap_median:.4f}  IQR={diag.gap_iqr:.4f}"
    )


# --------------------------------------------------------------------------- #
# Pool sourcing + build/score wiring (reuses sealed)
# --------------------------------------------------------------------------- #

@dataclass(kw_only=True)
class ValidateBuilderConfig:
    #: The corpus whose drafted pools are built; None has a draft worker draft new ones.
    pools_from: Path | None = None
    set_code: str | None = None
    n_pools: int = 300
    scorer_checkpoint: Path
    picker_checkpoint: Path
    cards_path: Path
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None


def validate_builder(config: ValidateBuilderConfig) -> str:
    """Build every pool with the picker and twice with the search; returns the report."""
    device = select_device()
    cards = ConvertedCards(config.cards_path, card_embeddings_path=config.card_embeddings_path)
    scorer = load_scorer(config.scorer_checkpoint, device)
    picker = Builder.picking(config.picker_checkpoint, cards)
    search = Builder.searching(scorer, cards)
    log(f"Loaded scorer + picker on {device}")

    pools = _drafted_pools(config)
    log(f"Sourced {len(pools)} pools; building picker + 2 deck searches each...")

    def scores_of(pool: list[str]) -> list[float]:
        return score_decks(
            scorer, [builder.build(pool) for builder in (picker, search, search)], cards)

    scored = _score_buildable(pools, picker, scores_of)
    log(
        f"Done: {len(scored)} pools scored "
        f"({len(pools) - len(scored)} skipped for < {NONLAND_DECK_SIZE} embeddable cards)"
    )
    return _report(_diagnose(
        [picked for picked, _, _ in scored], [first for _, first, _ in scored],
        [second for _, _, second in scored],
    ))


def _drafted_pools(config: ValidateBuilderConfig) -> list[list[str]]:
    if config.pools_from is None:
        return _fresh_draft_pools(config.set_code, config.n_pools)
    return _corpus_pools(config.pools_from, config.n_pools)


def _corpus_pools(path: Path, limit: int) -> list[list[str]]:
    """Every drafter's draft pool of a drafts corpus, up to ``limit`` of them."""
    pools = (
        pool for record in read_records(path)
        for pool in DraftGeometry.from_record(record).draft_pools(record.boosters)
    )
    return list(islice(pools, limit))


def _score_buildable(
    pools: list[list[str]], builder: Builder, scores_of: Callable[[list[str]], list[float]],
) -> list[list[float]]:
    """``scores_of`` each pool ``builder`` can build from, with a progress line
    every twentieth of the pools."""
    scored: list[list[float]] = []
    total = len(pools)
    report_every = max(1, total // 20)
    for i, pool in enumerate(pools, start=1):
        if builder.can_build(pool):
            scored.append(scores_of(pool))
        if i % report_every == 0 or i == total:
            log(f"  {i}/{total} pools  ({len(scored)} scored, {i - len(scored)} skipped)")
    return scored


def _fresh_draft_pools(set_code: str | None, limit: int) -> list[list[str]]:
    """Run the draft worker and return freshly-*drafted* pools (``packs × P`` cards).

    "Fresh pools" for this diagnostic means freshly *drafted* pools — the exact
    45-card shape the picker labels in ``generate-draft-data`` — not 6-booster
    sealed pools, whose 23-of-~75 selection problem is a different distribution
    and would make the gating decision misleading (spec §5.3). Drives
    ``DraftWorkerMain`` (restarting on crash) and reconstructs each drafter's draft pool
    from the booster transcript until ``limit`` pools are collected.
    """
    launch = DraftWorkerLaunch(
        agent_mix=[("forge-full", 6), ("forge-r30", 1), ("forge-r100", 1)], set_code=set_code)
    collector = _FreshPools(limit)
    attempts = 0
    max_attempts = 50  # bound restarts so a broken Forge can't loop forever
    log(f"Drafting fresh pools (target {limit}, set={set_code or 'random per draft'})...")
    while len(collector.pools) < limit and attempts < max_attempts:
        attempts += 1
        worker = start_draft_worker(launch)
        try:
            if collector.read_worker(worker):
                return collector.pools
        finally:
            worker.stop()
    log(f"  collected {len(collector.pools)} pools from {collector.drafts} drafts")
    return collector.pools


class _FreshPools:
    """The pools :func:`_fresh_draft_pools` has collected so far, and the
    number of drafts they came from."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.pools: list[list[str]] = []
        self.drafts = 0

    def read_worker(self, worker: DraftWorker) -> bool:
        """Take the pools of every draft ``worker`` finishes; True once ``limit``
        pools are collected."""
        return any(
            isinstance(event, DraftTranscript) and self._add_draft(event)
            for event in worker.events()
        )

    def _add_draft(self, transcript: DraftTranscript) -> bool:
        """Take one draft's draft pools; True when that reached ``limit``."""
        for pool in transcript.draft_pools():
            self.pools.append(pool)
            if len(self.pools) >= self.limit:
                log(f"  collected {len(self.pools)} pools from {self.drafts + 1} drafts")
                return True
        self.drafts += 1
        if self.drafts % 5 == 0:
            log(f"  {self.drafts} drafts -> {len(self.pools)} pools")
        return False
