"""Shared helpers for the draft-corpus colour/lane diagnostics.

Imported by the draft-corpus scripts beside it and by ``draft_probes/``.

What lives here: the corpus arguments the draft-corpus CLIs share
(``--drafts LABEL=PATH``, ``--cards-path``, ``--agents``, ``--winnability-labels``), streaming
``drafts.jsonl`` with each record's geometry and a drafter's pick decisions, the
prefix-deck-scores reader, the per-pick curves built from it and the models that
produce those scores, the ``shrunk_play_score`` card grader, resolving a card's
WUBRG colour identity from its converted-card ``.txt``, a drafter's colour lane,
and the colour summaries the lane diagnostics share (top-two lane, mana-base
width, effective colour count).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from _lib.corpora import load_winnability_labels

from draft.domain.draft_geometry import DraftGeometry, DraftRecord
from draft.infrastructure import draft_record_io
from price_predictor.domain.value_objects import (  # noqa: F401 (WUBRG re-exported)
    WUBRG,
    cost_colours,
)
from sealed.infrastructure.converted_card_locator import ConvertedCardLocator

BASIC_LAND_TYPES = frozenset(
    {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}
)


class ColourResolver:
    """Card name -> WUBRG colour identity, memoized, from the converted corpus.

    An empty frozenset means colourless (artifact / land / devoid), which every
    caller treats as "always on-colour" and therefore excludes from the
    off-lane statistics.
    """

    def __init__(self, cards_path: Path) -> None:
        self._locator = ConvertedCardLocator(cards_path)
        self._cache: dict[str, frozenset] = {}
        self.unresolved: Counter = Counter()

    def __call__(self, card_name: str) -> frozenset:
        cached = self._cache.get(card_name)
        if cached is not None:
            return cached
        text = self._locator.load_text(card_name)
        if text is None:
            self.unresolved[card_name] += 1
            out: frozenset = frozenset()
        else:
            out = cost_colours(text.mana_cost_line())
        self._cache[card_name] = out
        return out


@dataclass(frozen=True)
class Decision:
    """One pick a drafter made: the cards still in the pack and the one it took.

    ``legal`` is the pack as the drafter saw it, ``taken`` first; ``pack`` and
    ``pick`` are 1-based.
    """

    pack: int
    pick: int
    taken: str
    legal: list[str]


@dataclass(frozen=True)
class Lane:
    """A drafter's colour lane, judged card by card through a colour resolver.

    A colourless card is on no lane and off none -- it fits every deck -- so
    ``on`` and ``off`` are both false for it. A gold card is off-lane unless the
    lane covers every colour in it.
    """

    colours: frozenset
    resolve: ColourResolver

    def on(self, card: str) -> bool:
        c = self.resolve(card)
        return bool(c) and c <= self.colours

    def off(self, card: str) -> bool:
        c = self.resolve(card)
        return bool(c) and not c <= self.colours


class Corpus(NamedTuple):
    """One ``--drafts`` corpus: the label its report is headed by, and its
    ``drafts.jsonl``."""

    label: str
    path: Path


def parse_drafts_arg(value: str) -> Corpus:
    """``LABEL=PATH`` -> its corpus; a bare ``PATH`` labels by file stem."""
    if "=" in value:
        label, _, raw = value.partition("=")
        return Corpus(label.strip(), Path(raw.strip()))
    path = Path(value)
    return Corpus(path.stem, path)


DRAFTS_HELP = "corpus to analyze; repeatable. Bare PATH labels by file stem."


def add_corpus_arguments(parser: argparse.ArgumentParser, *,
                         drafts_help: str = DRAFTS_HELP) -> None:
    """``--drafts LABEL=PATH`` (repeatable, read as :class:`Corpus`) and
    ``--cards-path``, the converted cards the corpora's colours are read from."""
    parser.add_argument("--drafts", action="append", required=True, metavar="LABEL=PATH",
                        type=parse_drafts_arg, help=drafts_help)
    parser.add_argument("--cards-path", type=Path, required=True)


def add_agents_argument(parser: argparse.ArgumentParser, *, default_text: str = "all seen") -> None:
    """``--agents``, the mix labels to report; read it with :func:`agents_from`."""
    parser.add_argument("--agents", default=None,
                        help=f"comma-separated mix labels to report (default: {default_text})")


def agents_from(args: argparse.Namespace) -> tuple[str, ...] | None:
    """The ``--agents`` labels, in their order; None when every agent is reported."""
    return tuple(a.strip() for a in args.agents.split(",")) if args.agents else None


def add_winnability_labels_arguments(parser: argparse.ArgumentParser, *, required: bool = True,
                           help: str | None = None) -> None:
    """``--winnability-labels`` (a ``winnability-labels.txt``) and ``--min-obs``, the in-deck
    observations a card needs before its label counts."""
    parser.add_argument("--winnability-labels", type=Path, required=required, help=help)
    parser.add_argument("--min-obs", type=int, default=20)


def read_records(path: Path) -> Iterator[tuple[DraftRecord, DraftGeometry]]:
    """Stream one ``(record, geometry)`` per complete JSONL line; a record
    missing a field ends the script with exit 2 and the message."""
    with draft_record_io.exit_2_on_missing_draft_field():
        for record in draft_record_io.read_records(path):
            yield record, DraftGeometry.from_record(record)


def seat_decisions(record: DraftRecord, geometry: DraftGeometry,
                   seat: int) -> Iterator[Decision]:
    """Every pick ``seat`` made, in (pack, pick) order."""
    for pack in range(1, geometry.packs + 1):
        for pick in range(1, geometry.pack_size + 1):
            legal = geometry.legal_actions(record, seat, pack, pick)
            yield Decision(pack, pick, legal[0], legal)


def iter_prefix_records(path: Path) -> Iterator[dict]:
    """The records of one prefix-deck-scores JSONL file; a torn final line from
    an interrupted run is skipped."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


#: The agents the gen-4 prefix-deck-score corpora seat, in the order the prefix
#: report and its chart list them.
PREFIX_AGENTS = ("forge-full", "gen1", "gen3", "gen4")


def read_prefix_scores(paths: Iterable[Path]):
    """``(rows, agent_of)`` from prefix-deck-scores JSONL files.

    ``rows`` maps a drafter, ``(draft_id, seat)``, to ``{n_picks: deck_score}`` and
    ``agent_of`` the drafter to its agent.
    """
    rows: dict = defaultdict(dict)
    agent_of: dict = {}
    for path in map(Path, paths):
        for r in iter_prefix_records(path):
            key = (r["draft_id"], r["seat"])
            rows[key][r["n_picks"]] = r["deck_score"]
            agent_of[key] = r["agent"]
    return rows, agent_of


def prefix_curves(rows: dict, agent_of: dict) -> tuple[dict, dict]:
    """``(level, added)`` per ``(agent, n_picks)``: every drafter's prefix deck score,
    and its step ``score(t) - score(t-1)`` against itself. Both are defaultdicts
    of lists, so a cell no drafter reached reads as empty."""
    level: dict = defaultdict(list)
    added: dict = defaultdict(list)
    for key, by_t in rows.items():
        agent = agent_of[key]
        for t, score in by_t.items():
            if score is None:
                continue
            level[(agent, t)].append(score)
            prev = by_t.get(t - 1)
            if prev is not None:
                added[(agent, t)].append(score - prev)
    return level, added


@dataclass(frozen=True)
class ModelPaths:
    """The converted cards and the two checkpoints a pool is scored with."""

    cards_path: Path
    scorer: Path
    picker: Path


@dataclass(frozen=True)
class ScoringKit:
    """The deck labeler for full pools and the bare scorer for scoring a pool as
    is, over one shared card locator."""

    labeler: object
    scorer: object
    locator: ConvertedCardLocator


def load_scoring_kit(models: ModelPaths, build_method: str) -> ScoringKit:
    """The :class:`ScoringKit` over ``models``, building decks by ``build_method``."""
    from price_predictor.infrastructure.torch_checkpoint import exit_2_on_missing_entry

    locator = ConvertedCardLocator(models.cards_path)
    with exit_2_on_missing_entry():
        return _scoring_kit(models, build_method, locator)


def _scoring_kit(models: ModelPaths, build_method: str, locator) -> ScoringKit:
    import torch

    from draft.application.generate_draft_data import GenerateDraftDataConfig, build_labeler
    from sealed.infrastructure.scorer_store import ScorerStore

    labeler = build_labeler(GenerateDraftDataConfig(
        n_drafts=0, agent_mix=[], scorer_checkpoint=models.scorer,
        picker_checkpoint=models.picker, cards_path=models.cards_path,
        build_method=build_method,     # never leave this defaulted: it defaults to picker
        # The labeler writes nothing; the config's output paths have no default.
        output_path=Path(os.devnull), worker_log_dir=Path(os.devnull),
    ), locator=locator)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return ScoringKit(labeler, ScorerStore().load_model(models.scorer, device), locator)


def winnability_label_axes(path: Path, columns: Mapping[str, str],
                  min_in_deck: int = 0) -> dict[str, dict[str, float]]:
    """card -> ``{key: value}`` for each ``key -> column`` of ``winnability-labels.txt``,
    for cards seen in at least ``min_in_deck`` decks; blank cells (no signal) are
    left out of a card's dict."""
    return {name: {key: row[column] for key, column in columns.items()
                   if row[column] is not None}
            for name, row in load_winnability_labels(path, min_in_deck).items()}


def play_score(path: Path, min_in_deck: int = 0) -> dict[str, float]:
    """card -> ``shrunk_play_score``, for cards seen in at least ``min_in_deck``
    decks; a card with a blank cell is skipped."""
    axes = winnability_label_axes(path, {"play_score": "shrunk_play_score"}, min_in_deck)
    return {name: row["play_score"] for name, row in axes.items() if row}


def top_two_colours(pool: list[str], colours: ColourResolver) -> set[str]:
    """The two colours the drafter drafted most cards in - its eventual "lane".

    Anchoring the off-lane statistics on the top *two* rather than on the built
    deck's colours is deliberate: a deck that ends up five colours would score
    as perfectly on-colour against itself, which is exactly the behaviour these
    diagnostics exist to detect.
    """
    counts: Counter = Counter()
    for card in pool:
        for colour in colours(card):
            counts[colour] += 1
    return {colour for colour, _ in ranked_colours(counts)[:2]}


def ranked_colours(counts: Counter) -> list[tuple[str, int]]:
    """``(colour, count)`` pairs, the most-drafted colour first.

    Ties are broken by colour letter, not by Counter insertion order: the
    latter derives from frozenset iteration, whose order follows per-process
    randomized string hashing, and would make the whole report irreproducible
    for any drafter whose 2nd and 3rd colours are level.
    """
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def mana_base_width(deck: list[str]) -> int:
    """Distinct basic land types in a built deck - its effective colour count.

    Read off the deck the builder actually assembled, so it reflects the pool's
    coherence rather than the pick-level colour spread.
    """
    return len({card for card in deck if card in BASIC_LAND_TYPES})


def effective_colour_count(counts: Counter, coverage: float = 0.8) -> int:
    """Smallest k whose top-k colours hold ``coverage`` of the coloured cards.

    Size-robust, so a 15-card pool after pack 1 and a 45-card pool after pack 3
    are directly comparable.
    """
    total = sum(counts.values())
    if total == 0:
        return 0
    running = 0
    for rank, (_, n) in enumerate(ranked_colours(counts), start=1):
        running += n
        if running >= coverage * total:
            return rank
    return len(counts)
