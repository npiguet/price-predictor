"""The flags of ``train-scorer``, and which of them a resumed run inherits
from its checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from sealed.infrastructure.command_line._paths import _add_card_embeddings_path
from sealed.infrastructure.trainer_resume import ResumableFlags

#: The flags that size the scorer: a run starting from a checkpoint takes them
#: from it and refuses them on the command line.
ARCHITECTURE_FLAGS: tuple[str, ...] = (
    "n_layers", "n_heads", "n_seeds", "d_ff", "mlp_hidden", "dropout",
)


def add_flags(train_parser: argparse.ArgumentParser) -> None:
    """Every flag of ``train-scorer``.

    Every resumable training flag registers with default=None (sentinel) so
    the run can apply resume-precedence resolution: explicit CLI > resumed
    ``training_config`` > dataclass default (FR-010,
    contracts/checkpoint-format.md §Resume Precedence)."""
    _add_scorer_path_flags(train_parser)
    _add_scorer_start_flags(train_parser)
    _add_scorer_training_flags(train_parser)
    _add_scorer_architecture_flags(train_parser)
    _add_scorer_phase_flags(train_parser)
    _add_scorer_schedule_flags(train_parser)


def _add_scorer_path_flags(train_parser: argparse.ArgumentParser) -> None:
    """The corpus, the embeddings and the run directory."""
    train_parser.add_argument(
        "--outcomes-path",
        default=None,
        help=(
            "Path to match outcomes file. Required unless --resume. "
            "Resumable: on --resume, falls back to the resumed checkpoint's "
            "value when omitted."
        ),
    )
    train_parser.add_argument(
        "--cards-path",
        default=None,
        help=(
            "Directory with .npz card embeddings. Required unless --resume. "
            "Resumable."
        ),
    )
    _add_card_embeddings_path(train_parser, resumable=True)
    train_parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Directory for saving checkpoints (the run directory). "
            "Required unless --resume. Resumable."
        ),
    )


def _add_scorer_start_flags(train_parser: argparse.ArgumentParser) -> None:
    """What a run starts from: a resumed run, a Phase A scorer, an encoder
    and its vocabulary."""
    train_parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Path to checkpoint to resume training from. Mutually exclusive with "
            "--scorer-checkpoint. Phase-locked: a Phase A checkpoint may only "
            "resume with --card-encoder-lr 0; a Phase B checkpoint requires a "
            "non-zero --card-encoder-lr."
        ),
    )
    train_parser.add_argument(
        "--scorer-checkpoint",
        default=None,
        help=(
            "Start from the weights of a Phase A checkpoint (the starting checkpoint) for a "
            "fresh Phase B run (no default). Mutually exclusive with --resume "
            "and with any architecture flag (architecture is inherited from "
            "the checkpoint's stored config)."
        ),
    )
    train_parser.add_argument(
        "--encoder-checkpoint",
        default=None,
        help=(
            "Source of encoder weights when starting a fresh Phase B run via "
            "--scorer-checkpoint (required then). "
            "No effect on Phase A. Forbidden when explicitly passed alongside "
            "a Phase B --resume (the resumed checkpoint already carries "
            "fine-tuned encoder weights)."
        ),
    )
    train_parser.add_argument(
        "--vocab-path",
        default=None,
        help=(
            "The vocabulary the card encoder was trained with (build-vocab "
            "--vocab-path). Required to start a fresh Phase B run; inherited "
            "from the checkpoint on a Phase B --resume; refused on Phase A."
        ),
    )


def _add_scorer_training_flags(train_parser: argparse.ArgumentParser) -> None:
    """How long and how fast the scorer trains."""
    train_parser.add_argument(
        "--epochs", type=int, default=None,
        help="Number of training epochs (default: 100). Resumable.",
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Training batch size (default: 64). Resumable.",
    )
    train_parser.add_argument(
        "--lr", type=float, default=None,
        help="Scorer learning rate (default: 1e-5). Resumable.",
    )


#: The architecture flags: (flag, type, help text before the shared "Forbidden" sentence).
_SCORER_ARCHITECTURE_FLAG_SPECS: tuple[tuple[str, type, str], ...] = (
    ("--n-layers", int, "Number of Set Transformer SAB layers (default: 6). "),
    ("--n-heads", int, "Number of attention heads (default: 4). "),
    ("--n-seeds", int, "Number of PMA seed vectors (default: 4). "),
    ("--d-ff", int, "Feed-forward dimension in SAB layers (default: 1088). "),
    ("--mlp-hidden", int, "Hidden dimension of the scoring MLP head (default: 256). "),
    ("--dropout", float, "Dropout rate (default: 0.2). "),
)


def _add_scorer_architecture_flags(train_parser: argparse.ArgumentParser) -> None:
    """The scorer's shape, which a resumed run or one with a starting checkpoint inherits."""
    for flag, kind, text in _SCORER_ARCHITECTURE_FLAG_SPECS:
        train_parser.add_argument(
            flag, type=kind, default=None,
            help=text + "Forbidden alongside --resume or --scorer-checkpoint.",
        )


def _add_scorer_phase_flags(train_parser: argparse.ArgumentParser) -> None:
    """Phase A or B, and how long to wait for a new peak."""
    train_parser.add_argument(
        "--card-encoder-lr", type=float, default=None,
        help=(
            "Encoder parameter group's learning rate (default: 0.0). "
            "0 = Phase A (card encoder left as it is, reads stored card embeddings). "
            "Non-zero = Phase B (card encoder fine-tuned alongside the scorer); "
            "Phase B requires --scorer-checkpoint xor --resume."
        ),
    )
    train_parser.add_argument(
        "--patience", type=int, default=None,
        help=(
            "Early-stop after this many consecutive epochs without a new "
            "peak scorer accuracy (default: 5). Resumable."
        ),
    )


def _add_scorer_schedule_flags(train_parser: argparse.ArgumentParser) -> None:
    """The split, the encoder chunking, the gradient cap and the margin weighting."""
    train_parser.add_argument(
        "--validation-fraction", type=float, default=None,
        help="Fraction of examples in the validation set (default: 0.2). Resumable.",
    )
    train_parser.add_argument(
        "--random-seed", type=int, default=None,
        help="RNG seed for the deterministic training/validation split (default: 42). Resumable.",
    )
    train_parser.add_argument(
        "--encoder-chunk-size", type=int, default=None,
        help=(
            "Phase B only: run the encoder forward in chunks of this many "
            "unique cards at a time, with gradient checkpointing per chunk "
            "so activation memory is bounded (default: 128). Lower this if "
            "you still hit CUDA OOM; raise it if you have headroom and want "
            "the extra throughput. Resumable."
        ),
    )
    train_parser.add_argument(
        "--max-grad-norm", type=float, default=None,
        help=(
            "Per-parameter-group L2 norm cap applied between backward and "
            "optimizer step (default: 100.0). Set high enough that clipping "
            "only fires on real spikes; too-low values silently throttle "
            "the effective learning rate. The per-epoch report prints the "
            "mean and max pre-clip norm per group so you can verify "
            "clipping is rare. Resumable."
        ),
    )
    train_parser.add_argument(
        "--margin-weighting",
        choices=["linear", "log"],
        default=None,
        help=(
            "Weight each pairwise (winner, loser) example's contribution to "
            "the loss by the match margin |wins_A - wins_B| (Bo7: 1-4). "
            "'linear' uses the margin directly; 'log' uses log(1 + margin) "
            "for a dampened version if linear training proves unstable. "
            "Absent = unweighted (every match contributes equally, "
            "regardless of how decisive it was; current default). Best/latest "
            "checkpoint names gain an _mwlin / _mwlog suffix when set so "
            "weighted runs do not clobber unweighted ones at the same "
            "architecture. Resumable: on --resume, falls back to the resumed "
            "checkpoint's value when omitted."
        ),
    )


def load_checkpoint(path: Path) -> Any:
    """The scorer checkpoint at ``path``. The checkpoints package, and torch
    with it, load on the first call."""
    from sealed.domain.deck_scorer import DeckScorer
    from sealed.infrastructure.checkpoints import load_training_checkpoint

    return load_training_checkpoint(path, DeckScorer)


_RESUMABLE_FLAG_NAMES: tuple[str, ...] = (
    "outcomes_path", "cards_path", "card_embeddings_path", "checkpoint_dir",
    "encoder_checkpoint", "vocab_path",
    "epochs", "batch_size", "lr",
    "n_layers", "n_heads", "n_seeds", "d_ff", "mlp_hidden", "dropout",
    "card_encoder_lr", "patience", "validation_fraction", "random_seed",
    "encoder_chunk_size", "max_grad_norm", "margin_weighting",
)

#: ``train-scorer``'s resumable flags. A fresh run must give the three required
#: paths; a resumed run inherits them from its checkpoint, which must also
#: record the phase it ran in (``card_encoder_lr``).
RESUMABLE_FLAGS = ResumableFlags(
    _RESUMABLE_FLAG_NAMES,
    paths=frozenset({
        "outcomes_path", "cards_path", "card_embeddings_path", "checkpoint_dir",
        "encoder_checkpoint", "vocab_path",
    }),
    required_paths=("outcomes_path", "cards_path", "checkpoint_dir"),
    required_entries=("card_encoder_lr",),
    load=load_checkpoint,
)
