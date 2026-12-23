"""The ``play-draft-games`` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from forge_runner.worker_pool import worker_count

if TYPE_CHECKING:
    from draft.infrastructure.draft_game_worker import PodTable


def _build_play_draft_games_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "play-draft-games",
        help=(
            "Play Forge matches between the decks of one pod's drafters in a "
            "drafts.jsonl corpus, appending rows in the sealed match-outcome "
            "format. Tally them with scripts/analyze_winrates.py."
        ),
    )
    parser.set_defaults(func=run_play_draft_games)
    parser.add_argument(
        "--drafts-path", required=True,
        help="Corpus to sample from.",
    )
    parser.add_argument(
        "--run-id", action="append", dest="run_ids", default=None,
        help=(
            "Restrict sampling to records with this run_id; repeatable. "
            "Absent, the whole corpus is in scope."
        ),
    )
    parser.add_argument(
        "--output-path", required=True,
        help="Append target (a run directory's draft-games.txt).",
    )
    parser.add_argument(
        "--n-pairings", type=int, default=None,
        help=(
            "Stop once this many matches have been recorded by this run. "
            "Absent, play until interrupted."
        ),
    )
    parser.add_argument(
        "--best-of", type=int, default=3,
        help="Games per match; must be a positive odd integer (default: 3)",
    )
    parser.add_argument(
        "--include-mirrors", action="store_true",
        help="Keep pairings whose two drafters carry the same agent label",
    )
    parser.add_argument(
        "--forge-native-fraction", type=float, default=0.0,
        help=(
            "Share of forge-full drafters whose deck Forge rebuilds from their "
            "draft pool; those drafters are labelled forge-native (default: 0)"
        ),
    )
    parser.add_argument(
        "--workers", type=worker_count, default=12,
        help="Concurrent Forge worker processes, 1 to 12 (default: 12)",
    )


def run_play_draft_games(args: argparse.Namespace) -> int:
    """Play same-pod matches and append them in the sealed match-outcome format."""
    # ── Startup validation: everything checkable before a game is played ──
    if _play_flag_refusal(args):
        return 2
    records = _read_play_records(args)
    if records is None:
        return 2

    from draft.infrastructure.draft_game_worker import PodTable

    recorded = PodTable.of(records)
    if _nothing_to_pair(args, recorded):
        return 2
    _echo_play_startup(args, len(records), recorded)
    return _play(args, PodTable.of(records, args.forge_native_fraction))


def _play_flag_refusal(args: argparse.Namespace) -> bool:
    """Print the error and return True when a flag is out of its range."""
    if args.best_of < 1 or args.best_of % 2 == 0:
        print(
            f"Error: --best-of must be a positive odd integer, got {args.best_of}",
            file=sys.stderr,
        )
        return True
    if not 0.0 <= args.forge_native_fraction <= 1.0:
        print(
            "Error: --forge-native-fraction must be between 0 and 1, got "
            f"{args.forge_native_fraction}",
            file=sys.stderr,
        )
        return True
    if args.n_pairings is not None and args.n_pairings < 1:
        print(
            f"Error: --n-pairings must be a positive integer, got {args.n_pairings}",
            file=sys.stderr,
        )
        return True
    if args.workers < 1:
        print(
            f"Error: --workers must be a positive integer, got {args.workers}",
            file=sys.stderr,
        )
        return True
    return False


def _read_play_records(args: argparse.Namespace) -> list | None:
    """The corpus records in the --run-id scope, or None after printing why there are none."""
    from draft.infrastructure.drafts_corpus import read_records

    drafts_path = Path(args.drafts_path)
    if not drafts_path.exists():
        print(f"Error: corpus not found: {drafts_path}", file=sys.stderr)
        return None

    run_ids = args.run_ids
    records = [r for r in read_records(drafts_path) if not run_ids or r.run_id in run_ids]
    if not records:
        scope = f" matching --run-id {', '.join(run_ids)}" if run_ids else ""
        print(f"Error: no records in {drafts_path}{scope}", file=sys.stderr)
        return None
    return records


def _nothing_to_pair(args: argparse.Namespace, pods: PodTable) -> bool:
    """Print the error and return True when no pairing can be drawn from ``pods``."""
    if pods.can_pair(args.include_mirrors):
        return False
    print(
        "Error: no pair survives the --run-id and mirror filters. "
        f"Labels present: {', '.join(pods.labels) or '(none)'}. "
        "Pass --include-mirrors to play same-label pairings.",
        file=sys.stderr,
    )
    return True


def _echo_play_startup(args: argparse.Namespace, n_records: int, pods: PodTable) -> None:
    pairings = args.n_pairings if args.n_pairings is not None else "unbounded (Ctrl-C to stop)"
    print(f"Corpus:      {Path(args.drafts_path)} ({n_records} records, {pods.drafters} drafters)")
    print(f"Run ids:     {', '.join(args.run_ids or ['whole corpus'])}")
    print(f"Labels:      {', '.join(pods.labels)}")
    print(f"Pairings:    {pairings}")
    print(
        f"Matches:     best-of-{args.best_of}, {args.workers} workers, "
        f"mirrors {'included' if args.include_mirrors else 'excluded'}"
    )
    print(f"Output:      {args.output_path}")


def _play(args: argparse.Namespace, pods: PodTable) -> int:
    """Play, and map the outcome to an exit code."""
    from draft.application.play_draft_games import PlayDraftGamesConfig, play_draft_games
    from forge_runner.worker_pool import WorkerStartError

    config = PlayDraftGamesConfig(
        output_path=Path(args.output_path),
        n_pairings=args.n_pairings,
        best_of=args.best_of,
        include_mirrors=args.include_mirrors,
        workers=args.workers,
    )
    try:
        summary = play_draft_games(config, pods)
    except WorkerStartError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    # 130 only for an interrupt that arrived before the first match completed.
    # A clean bounded finish, and an interrupt after any match, are both 0.
    return 130 if summary.interrupted and summary.matches_played == 0 else 0
