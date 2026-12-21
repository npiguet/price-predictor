"""The flags of ``match-outcomes`` and where they send its two corpora."""

from __future__ import annotations

import argparse
from pathlib import Path

from price_predictor.domain.worker_status import ALLOW_DEGRADED_HELP
from price_predictor.infrastructure.forge_worker_pool import worker_count as forge_worker_count
from price_predictor.infrastructure.worker_stops import add_worker_stop_flags
from sealed.infrastructure.collection_flags import add_collection_flags
from sealed.infrastructure.forge_workers import WorkerDecks


def add_flags(match_parser: argparse.ArgumentParser) -> None:
    """Every flag of ``match-outcomes``."""
    _add_pool_and_worker_flags(match_parser)
    _add_side_deck_flags(match_parser)
    _add_match_and_corpus_flags(match_parser)
    _add_effect_record_flags(match_parser)


def _add_pool_and_worker_flags(match_parser: argparse.ArgumentParser) -> None:
    """The cards no pool may contain and the worker count."""
    match_parser.add_argument(
        "--exclude-cards",
        default=None,
        help=(
            "File of card names, one per line, that no pool may contain. "
            "Written by 'python -m effects holdout-cards'. The worker opens "
            "its own pool per match, so a depleted collection run needs this "
            "here rather than on generate-pools; without it the run plays "
            "full-strength pools and every game it collects holds held-out "
            "cards."
        ),
    )
    match_parser.add_argument(
        "--workers",
        type=forge_worker_count,
        default=12,
        help="Number of parallel Java worker processes to spawn, 1 to 12 (default: 12)",
    )


def _add_side_deck_flags(match_parser: argparse.ArgumentParser) -> None:
    """The generated-decks files each side samples from."""
    match_parser.add_argument(
        "--side-a-decks",
        default=None,
        help=(
            "Optional path to a generated-decks file (built by build-decks)."
            " When given, deck A in every match is sampled from this file"
            " and the 4 Forge build methods are NOT used to produce side A. When"
            " omitted, side A is built by the 4 Forge build methods (weights"
            " 4:3:2:1) on a freshly-generated pool from a random sealed-legal"
            " set, like Phase 0."
        ),
    )
    match_parser.add_argument(
        "--side-b-decks",
        default=None,
        help=(
            "Optional path to a generated-decks file. When given, deck B is"
            " produced by the 4 Forge build methods (weights 4:3:2:1) PLUS sampling"
            " from this file (weight --side-b-decks-weight). When omitted,"
            " deck B is produced by the 4 Forge build methods only. The Forge"
            " build methods always run, regardless of this flag — same-set pairing"
            " on deck A's set code is preserved."
        ),
    )
    match_parser.add_argument(
        "--side-b-decks-weight",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Weight of the file-sampled side-B build method relative to the 4 Forge"
            f" build methods (which carry weights 4:3:2:1, total 10). Default:"
            f" {WorkerDecks().side_b_weight}. Set higher to oversample"
            " generated decks against Forge build methods (e.g. 8 for a gen3 run"
            " that needs strong gen1+gen2 representation on side B). Only"
            " meaningful when --side-b-decks is given; supplying it without"
            " --side-b-decks is an error."
        ),
    )


def _add_match_and_corpus_flags(match_parser: argparse.ArgumentParser) -> None:
    """The games per match and where the two corpora go."""
    match_parser.add_argument(
        "--best-of",
        type=int,
        default=7,
        help=(
            "Number of games per match (best-of-N). Must be a positive odd integer."
            " Default: 7."
        ),
    )
    match_parser.add_argument(
        "--outcomes-dir",
        default=None,
        help=(
            "Directory the two sealed corpora, match-outcomes.txt and"
            " cards-played.txt, are appended to. Default: the --effect-records"
            " directory when given, so a collection keeps them in its own run"
            " directory; one of the two flags is required."
        ),
    )


# ── effect-record instrumentation (spec 023) ────────────────────────────
#
# The opt-in lives here rather than in `effects` because these matches were
# going to be played anyway: the instrumentation rides them and costs no extra
# simulation. Absent the flag, nothing changes — no effect records are written
# and match-outcomes.txt and cards-played.txt keep their exact format and
# content.


CARDS_FOLDER_HELP = (
    "The converted card tree the effect records' provenance keys join against"
    " (output/<module>/<gen>/converted/cardsfolder/): the conversion its"
    " run.json records must have converted the card scripts the workers read,"
    " or the run exits 1 before any worker starts. Required with"
    " --effect-records, and only with it"
)


def _add_effect_record_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--effect-records",
        default=None,
        help=(
            "Opt in to effect-record collection, writing JSONL shards to this"
            " directory. There is NO default: on this command collection is the"
            " opt-in, not the point. Absent, no effect records are written and"
            " this command behaves exactly as it does today."
        ),
    )
    parser.add_argument("--cards-folder", type=Path, default=None, help=CARDS_FOLDER_HELP)
    add_collection_flags(parser, directed_forks="probabilities")
    # The stop protocol needs the worker logs, which only a run collecting
    # effect records keeps; without them the worker pool kills as it always did.
    add_worker_stop_flags(parser, only_with="--effect-records")
    parser.add_argument(
        "--allow-degraded", action="store_true",
        help=ALLOW_DEGRADED_HELP + "; only with --effect-records",
    )


def outcomes_dir(args: argparse.Namespace) -> Path | None:
    """The directory ``match-outcomes.txt`` and ``cards-played.txt`` go to:
    ``--outcomes-dir``, else the ``--effect-records`` run directory, else None."""
    for value in (getattr(args, "outcomes_dir", None), getattr(args, "effect_records", None)):
        if value:
            return Path(value)
    return None
