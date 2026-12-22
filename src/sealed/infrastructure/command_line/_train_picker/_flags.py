"""The flags of ``train-picker``, and which of them a resumed run inherits
from its checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sealed.infrastructure.command_line._paths import _add_card_embeddings_path
from sealed.infrastructure.trainer_resume import ResumableFlags


def add_flags(parser: argparse.ArgumentParser) -> None:
    """Every flag of ``train-picker``.

    Resumable flags register with default=None so resume-precedence
    resolution (explicit CLI > resumed training_config > dataclass default)
    works."""
    _add_picker_path_flags(parser)
    _add_picker_start_flags(parser)
    _add_picker_architecture_flags(parser)
    _add_picker_objective_flags(parser)
    _add_picker_sampling_flags(parser)
    _add_picker_schedule_flags(parser)


def _add_picker_path_flags(parser: argparse.ArgumentParser) -> None:
    """The pools, the scorers, the embeddings and the run directory."""
    parser.add_argument(
        "--pools-path", default=None,
        help="Pre-generated pools file (SET_CODE;Card1|...). Required. Resumable.",
    )
    parser.add_argument(
        "--scorer-checkpoint", default=None,
        help=(
            "Training scorer used to compute the picker reward. Must exist. Required "
            "unless --resume. Resumable."
        ),
    )
    parser.add_argument(
        "--auditor-scorer-checkpoint", default=None,
        help=(
            "Optional second scorer; when set, enables the per-epoch auditor-scorer "
            "rank-correlation audit on the validation decks. Resumable."
        ),
    )
    parser.add_argument(
        "--cards-path", default=None,
        help="Directory of .npz card embeddings. Required unless --resume. Resumable.",
    )
    _add_card_embeddings_path(parser, resumable=True)
    parser.add_argument(
        "--checkpoint-dir", default=None,
        help=(
            "Output dir for latest.pt + best_{timestamp}.pt (the run directory). "
            "Required unless --resume. Resumable."
        ),
    )


def _add_picker_start_flags(parser: argparse.ArgumentParser) -> None:
    """What a run starts from: a resumed run or another picker's weights."""
    parser.add_argument(
        "--resume", default=None,
        help=(
            "Continue a stopped run from this checkpoint (weights, optimizer, "
            "epoch, best_validation_reward). The run keeps the --picker-checkpoint it "
            "started from as its reference picker. Architecture flags "
            "forbidden. Mutually exclusive with --picker-checkpoint."
        ),
    )
    parser.add_argument(
        "--picker-checkpoint", default=None,
        help=(
            "The starting checkpoint of a fresh run: its weights only. It is "
            "also the KL penalty's reference picker. Architecture flags "
            "forbidden. Required when --kl-coef is non-zero. Mutually exclusive "
            "with --resume, which inherits the run's own."
        ),
    )


#: The architecture flags: (flag, dest, type, help text before the shared
#: "Forbidden" sentence).
_PICKER_ARCHITECTURE_FLAG_SPECS: tuple[tuple[str, str, type, str], ...] = (
    ("--d-model", "d_model", int, (
        "Picker internal width (default: derived = embedding width). When set "
        "to a value other than the embedding width, a single input projection "
        "is inserted. "
    )),
    ("--n-layers", "n_layers", int, "Number of SAB layers (default: 4). "),
    ("--n-heads", "n_heads", int, "Attention heads per SAB (default: 8). "),
    ("--ff-dim", "d_ff", int, "Feed-forward dim (default: 4*d_model). "),
    ("--dropout", "dropout", float, "Dropout in SAB layers (default: 0.0). "),
)


def _add_picker_architecture_flags(parser: argparse.ArgumentParser) -> None:
    """The picker's shape, which a resumed run or a run from a starting checkpoint inherits."""
    for flag, dest, kind, text in _PICKER_ARCHITECTURE_FLAG_SPECS:
        parser.add_argument(
            flag, type=kind, default=None, dest=dest,
            help=text + "Forbidden alongside --resume / --picker-checkpoint.",
        )


def _add_picker_objective_flags(parser: argparse.ArgumentParser) -> None:
    """The loss: the pool-quality weight, advantage normalization and the objective."""
    parser.add_argument(
        "--pool-quality-weight", type=float, default=None, dest="pool_quality_weight",
        help=(
            "Coefficient on the MSE loss of the pool-quality head that predicts a pool's "
            "mean picker reward (default: 0.1). Resumable."
        ),
    )
    parser.add_argument(
        "--normalize-advantage", default=None,
        action=argparse.BooleanOptionalAction, dest="normalize_advantage",
        help=(
            "GRPO-style per-pool advantage normalization: divide the centered "
            "picker reward by the per-pool picker-reward std before weighting the "
            "picker loss. Sharpens the (otherwise tiny) signal when within-pool "
            "picker-reward variance is small (default: off). When enabled you may want "
            "a larger --entropy-coef, since the rescaled picker-loss term dominates "
            "the fixed-scale entropy/pool-quality terms. Resumable."
        ),
    )
    parser.add_argument(
        "--objective", default=None, choices=["reinforce", "topk"],
        dest="objective",
        help=(
            "Training objective (default: reinforce). 'reinforce' is the "
            "advantage-weighted picker loss with a per-pool baseline; "
            "'topk' is picker-reward-ranked (keep the --topk highest-"
            "picker-reward sampled decks per pool and maximize their log-prob, no "
            "baseline). Resumable and not architecture-locked, so a reinforce "
            "checkpoint can be continued or warm-started under topk."
        ),
    )
    parser.add_argument(
        "--topk", type=int, default=None, dest="topk",
        help=(
            "Decks kept per pool under --objective topk (default: 16). Must be "
            "between 1 and --n-samples; smaller = greedier. Resumable."
        ),
    )


def _add_picker_sampling_flags(parser: argparse.ArgumentParser) -> None:
    """How decks are sampled and how the optimizer steps."""
    parser.add_argument(
        "--batch-size", type=int, default=None, dest="batch_size",
        help="Pools per gradient step (default: 16). Resumable.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None, dest="n_samples",
        help="Sampled decks per pool per step (default: 64). Resumable.",
    )
    parser.add_argument(
        "--temperature", type=float, default=None, dest="temperature",
        help="Softmax temperature for sampling (default: 1.0). Resumable.",
    )
    parser.add_argument(
        "--entropy-coef", type=float, default=None, dest="entropy_coef",
        help="Initial entropy coefficient (default: 0.01). Resumable.",
    )
    parser.add_argument(
        "--entropy-decay-after", type=int, default=None, dest="entropy_decay_after",
        help=(
            "Consecutive improving-validation epochs before entropy decays "
            "(default: 5). Resumable."
        ),
    )
    parser.add_argument(
        "--lr", type=float, default=None, dest="lr",
        help="AdamW learning rate (default: 3e-4). Resumable.",
    )
    parser.add_argument(
        "--max-grad-norm", type=float, default=None, dest="max_grad_norm",
        help="Per-parameter-group L2 norm cap (default: 1.0). Resumable.",
    )


def _add_picker_schedule_flags(parser: argparse.ArgumentParser) -> None:
    """How long it trains, how it validates and the KL penalty."""
    parser.add_argument(
        "--epochs", type=int, default=None, dest="epochs",
        help="Maximum epochs (default: 100). Resumable.",
    )
    parser.add_argument(
        "--validation-fraction", type=float, default=None, dest="validation_fraction",
        help="Front fraction of the pools file in the validation set (default: 0.2). Resumable.",
    )
    parser.add_argument(
        "--evals-per-epoch", type=int, default=None, dest="evals_per_epoch",
        help=(
            "How many times to validate per epoch (default: 1 = once at epoch "
            "end). Each eval runs the full validation set and updates latest.pt "
            "and best_*.pt; --patience is counted in these evals (mini-epochs). "
            "Resumable."
        ),
    )
    parser.add_argument(
        "--patience", type=int, default=None, dest="patience",
        help=(
            "Early-stop after this many evals (mini-epochs) without validation reward "
            "improvement (default: 10). Equals epochs when --evals-per-epoch=1. "
            "Resumable."
        ),
    )
    parser.add_argument(
        "--kl-coef", type=float, default=None, dest="kl_coef",
        help=(
            "KL penalty coefficient against the reference picker, "
            "--picker-checkpoint (default: 0.0). Non-zero requires "
            "--picker-checkpoint, given or inherited on --resume. Resumable."
        ),
    )


#: The flags that size the picker: a run starting from a checkpoint takes them
#: from it and refuses them on the command line.
ARCHITECTURE_FLAGS: tuple[str, ...] = (
    "d_model", "n_layers", "n_heads", "d_ff", "dropout",
)


def load_checkpoint(path: Path) -> Any:
    """The picker checkpoint at ``path``. The checkpoints package, and torch
    with it, load on the first call."""
    from sealed.domain.deck_picker import DeckPicker
    from sealed.infrastructure.checkpoints import load_training_checkpoint

    return load_training_checkpoint(path, DeckPicker)


_RESUMABLE_PICKER_FLAG_NAMES: tuple[str, ...] = (
    "pools_path", "scorer_checkpoint", "auditor_scorer_checkpoint",
    "cards_path", "card_embeddings_path", "checkpoint_dir",
    "d_model", "n_layers", "n_heads", "d_ff", "dropout",
    "pool_quality_weight", "normalize_advantage", "objective", "topk",
    "batch_size", "n_samples", "temperature",
    "entropy_coef", "entropy_decay_after", "lr", "max_grad_norm",
    "epochs", "validation_fraction", "patience", "evals_per_epoch", "kl_coef",
    "picker_checkpoint",
)
#: ``train-picker``'s resumable flags. A fresh run must give the three required
#: paths; a resumed run inherits them from its checkpoint.
RESUMABLE_FLAGS = ResumableFlags(
    _RESUMABLE_PICKER_FLAG_NAMES,
    paths=frozenset({
        "pools_path", "scorer_checkpoint", "auditor_scorer_checkpoint",
        "cards_path", "card_embeddings_path", "checkpoint_dir", "picker_checkpoint",
    }),
    required_paths=("scorer_checkpoint", "cards_path", "checkpoint_dir"),
    load=load_checkpoint,
)
