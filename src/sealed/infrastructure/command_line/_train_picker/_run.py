"""The ``train-picker`` command: its parser and its run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sealed.infrastructure.command_line._train_picker._checks import (
    FLAG_CHECKS,
    RESOLVED_CHECKS,
    first_refusal,
)
from sealed.infrastructure.command_line._train_picker._flags import RESUMABLE_FLAGS, add_flags
from sealed.infrastructure.resume import ResumeRefused


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "train-picker",
        help="Train a deck picker via REINFORCE against the training scorer",
    )
    parser.set_defaults(func=run)
    add_flags(parser)


def _resolve_flags(args: argparse.Namespace) -> dict | int:
    """The run's resumable flags, resolved against ``--resume``'s checkpoint;
    exit 2 when that checkpoint is missing or lacks an entry the run needs, or
    when a required path is not given."""
    from sealed.application.train_picker import TrainPickerConfig
    from sealed.infrastructure.checkpoints import load_picker_checkpoint

    try:
        return RESUMABLE_FLAGS.resolve(args, TrainPickerConfig, load_picker_checkpoint).values
    except ResumeRefused as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _execute_train_picker(args: argparse.Namespace, resolved: dict) -> int:
    from sealed.application.train_picker import TrainPickerConfig, TrainPickerUseCase
    from sealed.domain.deck_picker import PickerArchitectureError

    config = TrainPickerConfig(
        resume=Path(args.resume) if args.resume else None, **resolved,
    )

    try:
        TrainPickerUseCase().execute(config)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except PickerArchitectureError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 6
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


def run(args: argparse.Namespace) -> int:
    """Execute the train-picker command."""
    flags_err = first_refusal(FLAG_CHECKS, args)
    if flags_err is not None:
        return flags_err

    resolved = _resolve_flags(args)
    if isinstance(resolved, int):
        return resolved

    resolved_err = first_refusal(RESOLVED_CHECKS, resolved)
    if resolved_err is not None:
        return resolved_err

    return _execute_train_picker(args, resolved)
