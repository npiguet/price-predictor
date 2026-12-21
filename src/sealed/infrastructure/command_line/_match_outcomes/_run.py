"""The ``match-outcomes`` command: its parser and its run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from price_predictor.infrastructure.cli_run_manifest import REFUSAL_DEST
from sealed.domain.collection_caps import CollectionCaps
from sealed.infrastructure.collection_flags import directed_fork_needs
from sealed.infrastructure.command_line._match_outcomes._checks import (
    check_conversion,
    checked_collection_caps,
)
from sealed.infrastructure.command_line._match_outcomes._flags import add_flags, outcomes_dir
from sealed.infrastructure.forge_workers import WorkerDecks

#: The match-outcomes corpus; the worker writes cards-played.txt beside it.
MATCH_OUTCOMES_FILE = "match-outcomes.txt"


def add_parser(subparsers) -> None:
    match_parser = subparsers.add_parser(
        "match-outcomes",
        help="Collect the match-outcomes corpus with Forge AI",
    )
    match_parser.set_defaults(func=run)
    add_flags(match_parser)


def worker_stop_settings(args: argparse.Namespace):
    """The workers' stop settings, or None (exit 2 named by
    :func:`worker_stop_error`) when a stop flag is given without
    ``--effect-records``."""
    from price_predictor.infrastructure.worker_stops import (
        DEFAULT_RECYCLE_SECONDS,
        DEFAULT_STOP_TIMEOUT,
        WorkerStopSettings,
    )

    timeout = getattr(args, "stop_timeout", None)
    recycle = getattr(args, "recycle_seconds", None)
    return WorkerStopSettings(
        timeout=DEFAULT_STOP_TIMEOUT if timeout is None else timeout,
        recycle_seconds=DEFAULT_RECYCLE_SECONDS if recycle is None else recycle,
    )


def run(args: argparse.Namespace) -> int:
    """Execute the match-outcomes command."""
    if args.best_of < 1 or args.best_of % 2 == 0:
        print(
            f"Error: --best-of must be a positive odd integer, got: {args.best_of}",
            file=sys.stderr,
        )
        return 2

    # --side-b-decks-weight uses argparse.SUPPRESS so the attribute is absent
    # from `args` when the user doesn't pass the flag. This lets us reject
    # "weight without --side-b-decks" while still supplying the runtime
    # default (WorkerDecks().side_b_weight) when only --side-b-decks is set.
    explicit_side_b_weight = getattr(args, "side_b_decks_weight", None)
    if args.side_b_decks is None and explicit_side_b_weight is not None:
        print(
            "Error: --side-b-decks-weight is only valid with --side-b-decks",
            file=sys.stderr,
        )
        return 2

    try:
        caps = checked_collection_caps(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return _supervise_match_outcomes(args, explicit_side_b_weight, caps)


def _supervise_match_outcomes(
    args: argparse.Namespace, explicit_side_b_weight: int | None, caps: CollectionCaps,
) -> int:
    """Run the match-outcomes supervisor over the checked flags: 2 when a
    worker cannot start, 1 when the converted tree's conversion or the
    workers' engine was refused (the reason reaches ``run.json``) or when
    matches recorded nothing, else 0."""
    from price_predictor.domain.converted_provenance import ConversionRefused
    from price_predictor.domain.worker_status import WorkerEngineRefused
    from price_predictor.infrastructure import forge_classpath, forge_worker_pool
    from sealed.application.match_outcomes import MatchOutcomeSupervisor, MatchRunOptions

    output_path = outcomes_dir(args) / MATCH_OUTCOMES_FILE
    side_a_decks = Path(args.side_a_decks) if args.side_a_decks else None
    side_b_decks = Path(args.side_b_decks) if args.side_b_decks else None
    side_b_decks_weight = (
        explicit_side_b_weight
        if explicit_side_b_weight is not None
        else WorkerDecks().side_b_weight
    )
    # Absent, the supervisor and its workers behave exactly as they do today:
    # no shard is opened and match-outcomes.txt and cards-played.txt keep their
    # format and content untouched (FR-030).
    effect_records = getattr(args, "effect_records", None)
    effect_records_dir = Path(effect_records) if effect_records else None
    if effect_records_dir is not None:
        print(f"Collecting effect records into {effect_records_dir}")
        print(caps.probe_announcement())

    exclude_cards = Path(args.exclude_cards) if args.exclude_cards else None
    try:
        # Before any worker: a missing JAR, java or list file would otherwise
        # surface only inside each worker's start.
        forge_classpath.check_worker_prerequisites(files={"--exclude-cards": exclude_cards})
        check_conversion(args, effect_records_dir)
        supervisor = MatchOutcomeSupervisor(
            worker_count=args.workers, output_path=output_path, best_of=args.best_of,
            options=MatchRunOptions(
                decks=WorkerDecks(
                    side_a=side_a_decks,
                    side_b=side_b_decks,
                    side_b_weight=side_b_decks_weight,
                    exclude_cards=exclude_cards,
                ),
                effect_records_dir=effect_records_dir,
                collection_caps=caps.as_system_properties(),
                worker_stop=worker_stop_settings(args),
                allow_degraded=getattr(args, "allow_degraded", False),
            ),
        )
        supervisor.steer_directed_forks(directed_fork_needs(args))
        supervisor.run()
    except (FileNotFoundError, forge_worker_pool.WorkerStartError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (ConversionRefused, WorkerEngineRefused) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        setattr(args, REFUSAL_DEST, str(exc))
        return 1

    # Matches played and no effect record written: the run's output is unusable.
    return 1 if supervisor.collected_nothing else 0
