"""Which runs ``train-picker`` refuses: the checks on the flags as given, and
those on the values once the resumed ones are resolved."""

from __future__ import annotations

import argparse
import sys

from sealed.infrastructure.command_line._train_picker._flags import ARCHITECTURE_FLAGS


def _resume_with_picker_checkpoint(args: argparse.Namespace) -> str | None:
    if args.resume is not None and args.picker_checkpoint is not None:
        return (
            "Error: --resume and --picker-checkpoint are mutually exclusive: "
            "--resume continues an existing run; --picker-checkpoint starts "
            "a fresh run from the weights of a starting checkpoint."
        )
    return None


def _architecture_flag_given(args: argparse.Namespace) -> str | None:
    """The first architecture flag given, or None."""
    return next(
        (flag for flag in ARCHITECTURE_FLAGS if getattr(args, flag) is not None),
        None,
    )


def _architecture_on_inherited(args: argparse.Namespace) -> str | None:
    if args.resume is not None or args.picker_checkpoint is not None:
        flag = _architecture_flag_given(args)
        if flag is not None:
            return (
                f"Error: architecture flag --{flag.replace('_', '-')} "
                "conflicts with --resume / --picker-checkpoint; architecture "
                "is inherited from the checkpoint's stored config. Omit the flag."
            )
    return None


#: The checks on the flags as given, in the order they refuse a run: each
#: returns its refusal, or None.
FLAG_CHECKS = (
    _resume_with_picker_checkpoint,
    _architecture_on_inherited,
)


def _no_pools(resolved: dict) -> str | None:
    if resolved["pools_path"] is None:
        return "Error: --pools-path is required."
    return None


def _kl_without_reference(resolved: dict) -> str | None:
    # A resumed run inherits its reference picker, so a checkpoint that
    # records none cannot continue a KL-penalised run.
    if resolved["kl_coef"] != 0 and resolved["picker_checkpoint"] is None:
        return (
            f"Error: --kl-coef is {resolved['kl_coef']} but there is no "
            "--picker-checkpoint, given or recorded by the --resume checkpoint. "
            "The KL penalty needs a reference picker: start a fresh run with "
            "--picker-checkpoint <path>, or resume with --kl-coef 0."
        )
    return None


def _topk_without_selection(resolved: dict) -> str | None:
    # Top-k objective needs real selection pressure: 1 <= topk < n_samples
    # (FR-039). topk == n_samples keeps every sampled deck = no selection.
    if resolved["objective"] == "topk":
        topk = int(resolved["topk"])  # type: ignore[arg-type]
        n_samples = int(resolved["n_samples"])  # type: ignore[arg-type]
        if not 1 <= topk < n_samples:
            return (
                f"Error: --topk must be between 1 and --n-samples-1 "
                f"({n_samples - 1}) for the topk objective, got {topk} with "
                f"--n-samples {n_samples}. topk == n_samples keeps every "
                "sampled deck, which removes all selection pressure."
            )
    return None


def _missing_scorer(resolved: dict) -> str | None:
    # Scorer must exist (FR-036).
    scorer_path = resolved["scorer_checkpoint"]
    if not scorer_path.exists():
        return (
            f"Error: scorer checkpoint not found at {scorer_path}. Train a "
            "scorer first (python -m sealed train-scorer), or pass an existing "
            "--scorer-checkpoint <path>."
        )
    return None


#: The checks on the resolved values, in the order they refuse a run.
RESOLVED_CHECKS = (
    _no_pools, _kl_without_reference, _topk_without_selection, _missing_scorer,
)


def first_refusal(checks, value) -> int | None:
    """Exit 2 printing the first of ``checks``' refusals of ``value``, or None."""
    for check in checks:
        refusal = check(value)
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return 2
    return None
