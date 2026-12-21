"""The ``train-scorer`` command: its parser and its run."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from sealed.application.train_scorer import TrainScorerConfig
from sealed.infrastructure.command_line._paths import _missing_paths_error
from sealed.infrastructure.command_line._train_scorer._flags import (
    REQUIRED_PATHS,
    RESUMABLE_FLAGS,
    add_flags,
)
from sealed.infrastructure.command_line._train_scorer._phases import (
    ScorerPhase,
    resolve_encoder_checkpoint,
    validate_exclusive_flags,
    validate_phase,
)


def add_parser(subparsers) -> None:
    train_parser = subparsers.add_parser(
        "train-scorer",
        help="Train the deck scorer on the match-outcomes corpus",
    )
    train_parser.set_defaults(func=run)
    add_flags(train_parser)


@dataclass(frozen=True)
class _ResumedScorer:
    """What ``--resume``'s checkpoint carries into the run (empty without it)."""

    training_config: dict | None = None
    is_phase_b: bool | None = None


def _load_scorer_checkpoints(args: argparse.Namespace) -> _ResumedScorer | int:
    """Load ``--resume``'s and ``--scorer-checkpoint``'s checkpoints; exit 2
    when one is missing or lacks an entry the run needs."""
    from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
    from sealed.infrastructure.checkpoints import ScorerStore

    resumed = _ResumedScorer()
    try:
        if args.resume is not None:
            loaded = ScorerStore().load_checkpoint(Path(args.resume))
            RESUMABLE_FLAGS.check_resumed(loaded.training_config, Path(args.resume))
            resumed = _ResumedScorer(loaded.training_config, loaded.encoder_state_dict is not None)
        if args.scorer_checkpoint is not None:
            ScorerStore().load_checkpoint(Path(args.scorer_checkpoint))
    except (FileNotFoundError, MissingCheckpointEntry) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return resumed


def _train_scorer_config(
    args: argparse.Namespace, resolved: dict, encoder_checkpoint: Path | None,
) -> TrainScorerConfig:
    return TrainScorerConfig(
        resume=Path(args.resume) if args.resume else None,
        scorer_checkpoint=(
            Path(args.scorer_checkpoint) if args.scorer_checkpoint else None
        ),
        encoder_checkpoint=encoder_checkpoint,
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

    resumed = _load_scorer_checkpoints(args)
    if isinstance(resumed, int):
        return resumed

    missing_err = _missing_paths_error(args, resumed.training_config, REQUIRED_PATHS)
    if missing_err is not None:
        return missing_err

    resolved = RESUMABLE_FLAGS.resolve(
        args,
        config_cls=TrainScorerConfig,
        resumed_config=resumed.training_config,
    )

    phase = ScorerPhase(
        card_encoder_lr=float(resolved["card_encoder_lr"]),
        resumed_is_phase_b=resumed.is_phase_b,
        encoder_checkpoint=resolve_encoder_checkpoint(args, resumed.training_config),
    )
    phase_err = validate_phase(args, phase)
    if phase_err is not None:
        return phase_err

    return _execute_train_scorer(_train_scorer_config(args, resolved, phase.encoder_checkpoint))
