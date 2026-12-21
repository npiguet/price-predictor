"""The ``train-picker`` command: its parser and its run."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from sealed.infrastructure.command_line._paths import _missing_paths_error
from sealed.infrastructure.command_line._train_picker._checks import (
    FLAG_CHECKS,
    RESOLVED_CHECKS,
    first_refusal,
)
from sealed.infrastructure.command_line._train_picker._flags import (
    REQUIRED_PATHS,
    RESUMABLE_FLAGS,
    add_flags,
)


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "train-picker",
        help="Train a deck picker via REINFORCE against the training scorer",
    )
    parser.set_defaults(func=run)
    add_flags(parser)


@dataclass(frozen=True)
class _ResumedPicker:
    """``--resume``'s recorded train config (None without it)."""

    training_config: dict | None = None


def _load_resumed_picker(args: argparse.Namespace) -> _ResumedPicker | int:
    """Load ``--resume``'s checkpoint; exit 2 when it is missing or lacks an
    entry the run needs."""
    from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
    from sealed.infrastructure.checkpoints import load_picker_checkpoint

    if args.resume is None:
        return _ResumedPicker()
    try:
        resumed = load_picker_checkpoint(Path(args.resume))
        RESUMABLE_FLAGS.check_resumed(resumed.training_config, Path(args.resume))
    except (FileNotFoundError, MissingCheckpointEntry) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return _ResumedPicker(resumed.training_config)


def _resolve_picker_args(args: argparse.Namespace, resumed: _ResumedPicker) -> dict:
    from sealed.application.train_picker import TrainPickerConfig

    return RESUMABLE_FLAGS.resolve(
        args,
        config_cls=TrainPickerConfig,
        resumed_config=resumed.training_config,
    )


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

    resumed = _load_resumed_picker(args)
    if isinstance(resumed, int):
        return resumed

    missing_err = _missing_paths_error(args, resumed.training_config, REQUIRED_PATHS)
    if missing_err is not None:
        return missing_err

    resolved = _resolve_picker_args(args, resumed)
    resolved_err = first_refusal(RESOLVED_CHECKS, resolved)
    if resolved_err is not None:
        return resolved_err

    return _execute_train_picker(args, resolved)
