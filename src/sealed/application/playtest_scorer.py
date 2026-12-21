"""Scorer playtest use case: from each fresh sealed pool, deck search with the
scorer builds one deck and forge-best another, and every scorer deck plays
every forge-best deck."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from price_predictor.domain.value_objects import ManaCost
from sealed.application.deck_assembly import (
    assemble_full_deck,
    load_pool_embeddings,
)
from sealed.domain.deck import BASIC_LAND_NAMES
from sealed.domain.deck_scorer import DeckScorer
from sealed.domain.deck_search import NONLAND_DECK_SIZE, DeckSearch
from sealed.domain.playtest_results import PlaytestResults, aggregate_results
from sealed.domain.round_robin_scheduling import row_major_pairings, split_evenly
from sealed.infrastructure.card_files import ConvertedCardLocator
from sealed.infrastructure.playtest_connector import PlaytestConnector
from sealed.infrastructure.pool_connector import PoolConnector
from sealed.infrastructure.pool_file_reader import parse_pools
from sealed.infrastructure.scorer_store import ScorerStore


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


def score_decks(
    model: DeckScorer,
    decks: list[list[str]],
    locator: ConvertedCardLocator,
) -> list[float]:
    """Score each deck's picked cards using the scorer model in one batched forward pass."""
    model.eval()
    if not decks:
        return []

    device = next(model.parameters()).device
    deck_embeddings = [_load_picked_embeddings(deck, locator) for deck in decks]
    lengths = [len(e) for e in deck_embeddings]
    if max(lengths, default=0) == 0:
        return [0.0] * len(decks)

    d_model = model.d_model
    deck_tensors = [
        torch.from_numpy(np.stack(embeds)) if embeds else torch.zeros(0, d_model)
        for embeds in deck_embeddings
    ]
    cards_t = torch.nn.utils.rnn.pad_sequence(
        deck_tensors, batch_first=True,
    ).to(device)
    lengths_t = torch.tensor(lengths, device=device)
    mask_t = torch.arange(cards_t.size(1), device=device)[None, :] < lengths_t[:, None]

    with torch.no_grad():
        out = model(cards_t, mask_t).squeeze(-1)
    return out.cpu().tolist()


def _load_picked_embeddings(
    deck: list[str], locator: ConvertedCardLocator,
) -> list[np.ndarray]:
    embeds: list[np.ndarray] = []
    for name in deck:
        if name.lower() in BASIC_LAND_NAMES:
            continue
        emb = locator.load_embedding(name)
        if emb is not None:
            embeds.append(emb)
    return embeds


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
            locator = ConvertedCardLocator(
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
        model = ScorerStore().load_model(checkpoint_path, device)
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
        pools_path.mkdir(exist_ok=True)
        print(f"Generating pools from set: {set_code or 'one random sealed-legal set'}")
        PoolConnector().generate(
            set_code, n_pools, pools_path, one_random_set=set_code is None,
        )
        pools = parse_pools(pools_path / "pools.txt")
        print(f"Pools opened from set: {', '.join(sorted({pool.set_code for pool in pools}))}")
        return [pool.cards for pool in pools]

    def _dump_decks(
        self,
        work_dir: Path,
        model: DeckScorer,
        deck_pairs: tuple[list[list[str]], list[list[str]]],
        locator: ConvertedCardLocator,
    ) -> None:
        """Write the scorer decks (A) and the forge-best decks (B), each deck
        with its score, beside the matches."""
        a_decks, b_decks = deck_pairs
        a_scores = score_decks(model, a_decks, locator)
        b_scores = score_decks(model, b_decks, locator)
        write_decks_file(work_dir / "decks-scorer.txt", a_decks, locator, a_scores)
        write_decks_file(work_dir / "decks-forge-best.txt", b_decks, locator, b_scores)


def _mana_value(cost: str) -> int:
    """The mana value (CR 202.3) of a cost string like ``{2}{R}{R}``; 0 for a
    card without one."""
    mana = ManaCost.parse_braces(cost)
    return int(mana.total_mana_value) if mana is not None else 0


def format_decks_for_display(
    decks: list[list[str]],
    locator: ConvertedCardLocator,
    scores: list[float],
) -> str:
    """Format decks for human inspection: one card per line with mana cost,
    blank-line-separated, with a `=== Deck N  score=X.XXXX ===` header.

    Cards within each deck are sorted by mana value ascending, with lands
    (no mana cost) grouped at the bottom and ties broken by name.
    """
    cost_cache: dict[str, str] = {}

    def cost_for(name: str) -> str:
        if name not in cost_cache:
            converted = locator.load_text(name)
            cost_cache[name] = (converted.mana_cost_line() if converted else None) or ""
        return cost_cache[name]

    lines: list[str] = []
    for i, deck in enumerate(decks):
        score = scores[i] if i < len(scores) else 0.0
        lines.append(f"=== Deck {i + 1}  score={score:+.4f} ===")
        deck_with_costs = [(card, cost_for(card)) for card in deck]
        deck_with_costs.sort(key=lambda pair: (pair[1] == "", _mana_value(pair[1]), pair[0]))
        for card, cost in deck_with_costs:
            lines.append(f"{card:<32}{cost}".rstrip())
        lines.append("")

    return "\n".join(lines)


def write_decks_file(
    path: Path,
    decks: list[list[str]],
    locator: ConvertedCardLocator,
    scores: list[float],
) -> None:
    path.write_text(format_decks_for_display(decks, locator, scores), encoding="utf-8")


def build_deck_pairs(
    model: DeckScorer,
    pools: list[list[str]],
    locator: ConvertedCardLocator,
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
    pools: list[list[str]], locator: ConvertedCardLocator,
) -> list[list[str]]:
    """The pools with at least ``NONLAND_DECK_SIZE`` embedded cards, in order."""
    return [
        pool for pool in pools
        if len(load_pool_embeddings(pool, locator)[1]) >= NONLAND_DECK_SIZE
    ]


def _build_a_decks(
    model: DeckScorer,
    pools: list[list[str]],
    locator: ConvertedCardLocator,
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
