"""Builder-validation diagnostic logic (FR-042).

Decides whether the fast picker can stand in for the slow ``DeckSearch``
as the data-gen label-builder. Over a few hundred drafted pools it builds each
pool both ways, scores both with the deck scorer, and reports:

- the picker-vs-search **Spearman** rank correlation (the gating number),
- the search−picker score-gap **median + IQR** (the named spread statistic),
- the search-vs-search reference correlation across two independent deck searches (the
  ceiling: how well deck search even tracks itself).

The pure statistics live in :func:`compute_diagnostic` (unit-tested without
torch/Forge); the surrounding builder/scorer wiring reuses ``sealed``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


@dataclass(frozen=True)
class BuilderDiagnostic:
    """The three reported numbers (FR-042, SC-007)."""

    picker_vs_search_spearman: float
    gap_median: float            # median of (search score − picker score)
    gap_iqr: float               # IQR of the same gap
    search_vs_search_spearman: float     # reference ceiling
    n_pools: int


def compute_diagnostic(
    picker_scores: list[float],
    search_scores_a: list[float],
    search_scores_b: list[float],
) -> BuilderDiagnostic:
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

    return BuilderDiagnostic(
        picker_vs_search_spearman=_spearman(picker, search_a),
        gap_median=float(med),
        gap_iqr=float(q3 - q1),
        search_vs_search_spearman=_spearman(search_a, search_b),
        n_pools=n,
    )


def format_diagnostic(diag: BuilderDiagnostic) -> str:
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
    pools_from: Path | None = None
    fresh_pools: bool = False
    set_code: str | None = None
    n_pools: int = 300
    scorer_checkpoint: Path
    picker_checkpoint: Path
    cards_path: Path
    #: The ``.npz`` embeddings' tree, laid out like ``cards_path``; None
    #: reads them beside the cards.
    card_embeddings_path: Path | None = None


def draft_pools_from_corpus(path: Path, limit: int) -> list[list[str]]:
    """Every drafter's draft pool from a ``drafts.jsonl``, up to ``limit`` pools."""
    from draft.domain.draft_geometry import DraftGeometry
    from draft.infrastructure.draft_record_io import read_records

    pools: list[list[str]] = []
    for record in read_records(path):
        geo = DraftGeometry.from_record(record)
        for seat_idx in range(geo.pod_size):
            pools.append(geo.draft_pool(record, seat_idx))
            if len(pools) >= limit:
                return pools
    return pools


def run_validate(config: ValidateBuilderConfig) -> BuilderDiagnostic:
    """Build each pool with picker + two deck searches, score, and diagnose."""
    import torch

    from sealed.application.deck_assembly import (
        assemble_full_deck,
        load_pool_embeddings,
    )
    from sealed.application.playtest_scorer import score_decks
    from sealed.domain.deck_picker import pick_walk
    from sealed.domain.deck_search import NONLAND_DECK_SIZE, DeckSearch
    from sealed.infrastructure.converted_card_locator import ConvertedCardLocator
    from sealed.infrastructure.picker_store import PickerStore
    from sealed.infrastructure.scorer_store import ScorerStore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    locator = ConvertedCardLocator(
        config.cards_path, card_embeddings_path=config.card_embeddings_path
    )

    scorer = ScorerStore().load_model(config.scorer_checkpoint, device)
    picker = PickerStore().load_model(config.picker_checkpoint, device)
    _log(f"Loaded scorer + picker on {device}")

    pools = _source_pools(config)
    _log(f"Sourced {len(pools)} pools; building picker + 2 deck searches each...")

    picker_scores: list[float] = []
    search_a: list[float] = []
    search_b: list[float] = []
    skipped = 0
    total = len(pools)
    report_every = max(1, total // 20)
    for i, pool in enumerate(pools, start=1):
        embeddings, valid = load_pool_embeddings(pool, locator)
        if len(valid) < NONLAND_DECK_SIZE:
            skipped += 1
            if i % report_every == 0 or i == total:
                _log(f"  {i}/{total} pools  ({len(picker_scores)} scored, {skipped} skipped)")
            continue
        embs = [embeddings[n] for n in valid]
        arr = np.stack(embs).astype(np.float32)
        cards = torch.from_numpy(arr).unsqueeze(0).to(device)
        mask = torch.ones(1, arr.shape[0], dtype=torch.bool, device=device)
        with torch.no_grad():
            logits, _ = picker(cards, mask)
        picker_deck = assemble_full_deck(
            pick_walk(logits[0].cpu(), embs, valid), locator,
        )
        search_deck_a = assemble_full_deck(
            DeckSearch(scorer, embeddings).build(valid), locator,
        )
        search_deck_b = assemble_full_deck(
            DeckSearch(scorer, embeddings).build(valid), locator,
        )
        scores = score_decks(scorer, [picker_deck, search_deck_a, search_deck_b], locator)
        picker_scores.append(scores[0])
        search_a.append(scores[1])
        search_b.append(scores[2])
        if i % report_every == 0 or i == total:
            _log(f"  {i}/{total} pools  ({len(picker_scores)} scored, {skipped} skipped)")

    _log(
        f"Done: {len(picker_scores)} pools scored "
        f"({skipped} skipped for < {NONLAND_DECK_SIZE} embeddable cards)"
    )
    return compute_diagnostic(picker_scores, search_a, search_b)


def _source_pools(config: ValidateBuilderConfig) -> list[list[str]]:
    if config.pools_from is not None:
        return draft_pools_from_corpus(config.pools_from, config.n_pools)
    if config.fresh_pools:
        return fresh_draft_pools(config.set_code, config.n_pools)
    raise ValueError("Provide either --pools-from or --fresh-pools")


def fresh_draft_pools(set_code: str | None, limit: int) -> list[list[str]]:
    """Run the draft worker and return freshly-*drafted* pools (``packs × P`` cards).

    "Fresh pools" for this diagnostic means freshly *drafted* pools — the exact
    45-card shape the picker labels in ``generate-draft-data`` — not 6-booster
    sealed pools, whose 23-of-~75 selection problem is a different distribution
    and would make the gating decision misleading (spec §5.3). Drives
    ``DraftWorkerMain`` (restarting on crash) and reconstructs each drafter's draft pool
    from the booster transcript until ``limit`` pools are collected.
    """
    from draft.application.agent_mix import format_agent_mix, parse_agent_mix
    from draft.infrastructure.draft_worker_connector import (
        DraftWorkerConnector,
        DraftWorkerLaunch,
    )
    from price_predictor.infrastructure.jvm_processes import kill_process_tree

    mix = format_agent_mix(parse_agent_mix("forge-full:6,forge-r30:1,forge-r100:1"))
    connector = DraftWorkerConnector()
    collector = _FreshPools(limit)
    attempts = 0
    max_attempts = 50  # bound restarts so a broken Forge can't loop forever
    _log(f"Drafting fresh pools (target {limit}, set={set_code or 'random per draft'})...")
    while len(collector.pools) < limit and attempts < max_attempts:
        attempts += 1
        proc = connector.start(DraftWorkerLaunch(agent_mix=mix, set_code=set_code))
        try:
            if collector.read_worker(proc):
                return collector.pools
        finally:
            kill_process_tree(proc)
    _log(f"  collected {len(collector.pools)} pools from {collector.drafts} drafts")
    return collector.pools


def _draft_pools(transcript: dict) -> Iterator[list[str]]:
    """Each drafter's draft pool, rebuilt from a worker transcript's boosters."""
    from draft.domain.draft_geometry import Booster, Drafter, DraftGeometry, DraftRecord

    boosters = [
        Booster(b["set_code"], list(b["picks"]))
        for b in transcript["boosters"]
    ]
    agents = [s["agent"] for s in transcript["drafters"]]
    record = DraftRecord(
        transcript["draft_id"], "", "",
        [Drafter(a, [], None) for a in agents], boosters,
    )
    geo = DraftGeometry.from_record(record)
    for seat_idx in range(geo.pod_size):
        yield geo.draft_pool(record, seat_idx)


class _FreshPools:
    """The pools :func:`fresh_draft_pools` has collected so far, and the
    number of drafts they came from."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.pools: list[list[str]] = []
        self.drafts = 0

    def read_worker(self, proc) -> bool:
        """Take the pools of every draft ``proc`` streams; True once ``limit``
        pools are collected."""
        from draft.application.generate_draft_data import parse_sentinel_line

        for line in proc.stdout:
            transcript = parse_sentinel_line(line)
            if transcript is not None and self._add_draft(transcript):
                return True
        return False

    def _add_draft(self, transcript: dict) -> bool:
        """Take one draft's draft pools; True when that reached ``limit``."""
        for pool in _draft_pools(transcript):
            self.pools.append(pool)
            if len(self.pools) >= self.limit:
                _log(f"  collected {len(self.pools)} pools from {self.drafts + 1} drafts")
                return True
        self.drafts += 1
        if self.drafts % 5 == 0:
            _log(f"  {self.drafts} drafts -> {len(self.pools)} pools")
        return False
