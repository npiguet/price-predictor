"""The ``train-scorer`` command: its parser and its run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sealed.application.train_scorer import TrainScorerConfig
from sealed.infrastructure.command_line._train_scorer._flags import RESUMABLE_FLAGS, add_flags
from sealed.infrastructure.command_line._train_scorer._phases import (
    ScorerPhase,
    validate_exclusive_flags,
    validate_phase,
)
from sealed.infrastructure.resume import Resumed, ResumeRefused


def add_parser(subparsers) -> None:
    train_parser = subparsers.add_parser(
        "train-scorer",
        help="Train the deck scorer on the match-outcomes corpus",
    )
    train_parser.set_defaults(func=run)
    add_flags(train_parser)


def _resolve_flags(args: argparse.Namespace) -> Resumed | int:
    """The run's resumable flags, resolved against ``--resume``'s checkpoint;
    exit 2 when that checkpoint or ``--scorer-checkpoint``'s is missing or
    lacks an entry the run needs, or when a required path is not given."""
    from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
    from sealed.infrastructure.checkpoints import load_scorer_checkpoint

    try:
        if args.scorer_checkpoint is not None:
            load_scorer_checkpoint(Path(args.scorer_checkpoint))
        return RESUMABLE_FLAGS.resolve(args, TrainScorerConfig, load_scorer_checkpoint)
    except (FileNotFoundError, MissingCheckpointEntry, ResumeRefused) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _train_scorer_config(args: argparse.Namespace, resolved: dict) -> TrainScorerConfig:
    return TrainScorerConfig(
        resume=Path(args.resume) if args.resume else None,
        scorer_checkpoint=(
            Path(args.scorer_checkpoint) if args.scorer_checkpoint else None
        ),
        **resolved,
    )


def _execute_train_scorer(config: TrainScorerConfig) -> int:
    from sealed.application.train_scorer import TrainScorerUseCase

    try:
        use_case = TrainScorerUseCase()
        use_case.execute(config)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


def run(args: argparse.Namespace) -> int:
    """Execute the train-scorer command."""
    exclusive_err = validate_exclusive_flags(args)
    if exclusive_err is not None:
        return exclusive_err

    resumed = _resolve_flags(args)
    if isinstance(resumed, int):
        return resumed

    resolved, checkpoint = resumed.values, resumed.checkpoint
    phase = ScorerPhase(
        card_encoder_lr=float(resolved["card_encoder_lr"]),
        resumed_is_phase_b=None if checkpoint is None else checkpoint.phase == "B",
        encoder_checkpoint=resolved["encoder_checkpoint"],
    )
    phase_err = validate_phase(args, phase)
    if phase_err is not None:
        return phase_err

    return _execute_train_scorer(_train_scorer_config(args, resolved))
