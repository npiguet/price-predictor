"""The ``playtest-scorer`` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from price_predictor.infrastructure.cli_helpers import add_dataclass_arg
from sealed.application.playtest_scorer import ScorerPlaytestConfig
from sealed.infrastructure.command_line._paths import (
    _add_card_embeddings_path,
    _add_cards_path,
    _card_embeddings_path,
)


def _build_playtest_scorer_parser(subparsers) -> None:
    playtest_parser = subparsers.add_parser(
        "playtest-scorer",
        help="Playtest the trained scorer's decks against the forge-best decks",
    )
    playtest_parser.set_defaults(func=run_playtest_scorer)
    playtest_parser.add_argument(
        "--checkpoint",
        required=True,
        help="Scorer checkpoint to playtest (e.g. best_l2_h4_s4_ff1088_mlp256.pt)",
    )
    _add_cards_path(playtest_parser)
    _add_card_embeddings_path(playtest_parser)
    add_dataclass_arg(
        playtest_parser, ScorerPlaytestConfig, "pools",
        help_text="Number of sealed pools to generate for the playtest",
    )
    add_dataclass_arg(
        playtest_parser, ScorerPlaytestConfig, "best_of",
        help_text="Number of games per match",
    )
    add_dataclass_arg(
        playtest_parser, ScorerPlaytestConfig, "workers",
        help_text="Number of parallel Java worker processes",
    )
    playtest_parser.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for match files (default: temp dir)",
    )
    playtest_parser.add_argument(
        "--set",
        default=None,
        dest="set_code",
        help=(
            "MTG set code to playtest on (e.g. RVR, MH3, BLB). When omitted,"
            " the Java pool worker draws one sealed-legal set for every pool."
        ),
    )
    playtest_parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume a previous run from --work-dir. Skips pool/deck/matches"
            " generation and re-enters the worker phase against the existing"
            " playtest-matches-*.txt files (workers skip already-completed"
            " matches based on outcomes line count). Requires --work-dir."
        ),
    )


def run_playtest_scorer(args: argparse.Namespace) -> int:
    """Execute the playtest-scorer command."""
    from sealed.application.playtest_scorer import ScorerPlaytestUseCase

    if args.resume and not args.work_dir:
        print("Error: --resume requires --work-dir", file=sys.stderr)
        return 2
    # The Java worker refuses an even best-of at startup, and the playtest's
    # supervisor restarts a worker that exits: caught here, or never caught.
    if args.best_of < 1 or args.best_of % 2 == 0:
        print(
            f"Error: --best-of must be a positive odd integer, got: {args.best_of}",
            file=sys.stderr,
        )
        return 2

    config = ScorerPlaytestConfig(
        checkpoint=Path(args.checkpoint),
        cards_path=Path(args.cards_path),
        card_embeddings_path=_card_embeddings_path(args),
        pools=args.pools,
        best_of=args.best_of,
        workers=args.workers,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        set_code=args.set_code,
        resume=args.resume,
    )

    try:
        use_case = ScorerPlaytestUseCase()
        use_case.execute(config)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0
