"""Which flag combinations ``train-scorer`` refuses: the two starting
checkpoints against each other and against the architecture flags, and the
Phase A/B rules that are knowable only once the resumed values are resolved."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from sealed.infrastructure.command_line._train_scorer._flags import ARCHITECTURE_FLAGS


def validate_exclusive_flags(args: argparse.Namespace) -> int | None:
    """Reject incompatible flag combinations that need only ``args``.

    Returns an exit code to propagate, or ``None`` to continue. Covers the
    --resume xor --scorer-checkpoint guard and the architecture-flags-forbidden
    -on-resume guard.
    """
    if args.resume is not None and args.scorer_checkpoint is not None:
        print(
            "Error: --resume and --scorer-checkpoint are mutually exclusive: "
            "--resume continues an existing run; --scorer-checkpoint starts "
            "a fresh Phase B run from a Phase A checkpoint.",
            file=sys.stderr,
        )
        return 2

    if args.resume is not None or args.scorer_checkpoint is not None:
        return _reject_architecture_flags(args)
    return None


def _reject_architecture_flags(args: argparse.Namespace) -> int | None:
    """Exit code 2 when an architecture flag is given beside the checkpoint
    the architecture comes from, else ``None``."""
    trigger = "--resume" if args.resume is not None else "--scorer-checkpoint"
    for flag in ARCHITECTURE_FLAGS:
        if getattr(args, flag) is not None:
            print(
                f"Error: architecture flag --{flag.replace('_', '-')} "
                f"conflicts with {trigger}; architecture is "
                "inherited from the checkpoint's stored config. "
                "Omit the flag.",
                file=sys.stderr,
            )
            return 2
    return None


@dataclass(frozen=True)
class ScorerPhase:
    """The phase a run asks for and the one its resumed checkpoint is in,
    knowable only after resume-precedence resolution."""

    card_encoder_lr: float
    #: None without --resume.
    resumed_is_phase_b: bool | None
    encoder_checkpoint: Path | None
    vocab_path: Path | None

    @property
    def requested_phase_b(self) -> bool:
        return self.card_encoder_lr != 0


def _starts_from_nothing(args: argparse.Namespace) -> bool:
    """Neither --scorer-checkpoint nor --resume: a fresh scorer."""
    return args.scorer_checkpoint is None and args.resume is None


def _phase_b_without_scorer(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    if phase.requested_phase_b and _starts_from_nothing(args):
        return (
            f"Error: --card-encoder-lr {phase.card_encoder_lr} requires either "
            "--scorer-checkpoint <phaseA>.pt (fresh Phase B kickoff) or "
            "--resume <phaseB>.pt (continuing Phase B). Phase B against a "
            "randomly-initialized scorer is not supported."
        )
    return None


def _scorer_checkpoint_on_phase_a(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    if args.scorer_checkpoint is not None and not phase.requested_phase_b:
        return (
            "Error: --scorer-checkpoint is only valid when starting a Phase B "
            "run; pass --card-encoder-lr <nonzero> alongside it. To continue a "
            "Phase A run, use --resume instead."
        )
    return None


def _fresh_phase_a(args: argparse.Namespace, phase: ScorerPhase) -> bool:
    """A Phase A run from a fresh scorer."""
    return _starts_from_nothing(args) and not phase.requested_phase_b


def _encoder_checkpoint_on_phase_a(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    if args.encoder_checkpoint is not None and _fresh_phase_a(args, phase):
        return (
            "Error: --encoder-checkpoint has no effect on a Phase A run "
            "(encoder is not in the training graph). Drop the flag, or add "
            "--scorer-checkpoint <phaseA>.pt and --card-encoder-lr <nonzero> to "
            "kick off Phase B."
        )
    return None


def _phase_letter(is_phase_b: bool) -> str:
    return "B" if is_phase_b else "A"


def _resumed_in_other_phase(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    resumed_is_phase_b = phase.resumed_is_phase_b
    if resumed_is_phase_b is not None and resumed_is_phase_b != phase.requested_phase_b:
        eff_lr = phase.card_encoder_lr if phase.requested_phase_b else 0
        return (
            f"Error: --resume {args.resume} is a Phase {_phase_letter(resumed_is_phase_b)} "
            f"checkpoint but --card-encoder-lr {eff_lr} requests Phase "
            f"{_phase_letter(phase.requested_phase_b)}. Use "
            "--scorer-checkpoint to start a fresh Phase B run from a Phase A "
            "checkpoint."
        )
    return None


def _resumes_phase_b(args: argparse.Namespace, phase: ScorerPhase) -> bool | None:
    """--resume of a Phase B checkpoint (falsy otherwise)."""
    return args.resume is not None and phase.resumed_is_phase_b


def _encoder_checkpoint_on_phase_b_resume(
    args: argparse.Namespace, phase: ScorerPhase,
) -> str | None:
    if args.encoder_checkpoint is not None and _resumes_phase_b(args, phase):
        return (
            "Error: --encoder-checkpoint conflicts with --resume on a Phase B "
            "checkpoint, which already carries fine-tuned encoder weights. "
            "Omit --encoder-checkpoint."
        )
    return None


def _phase_b_kickoff_without_encoder(
    args: argparse.Namespace, phase: ScorerPhase,
) -> str | None:
    # A fresh Phase B kickoff loads the encoder from `--encoder-checkpoint`;
    # Phase A skips the encoder load path entirely, and Phase B resumes pull
    # encoder weights from the resumed checkpoint.
    is_phase_b_fresh_kickoff = phase.requested_phase_b and args.resume is None
    if is_phase_b_fresh_kickoff and phase.encoder_checkpoint is None:
        return (
            "Error: --encoder-checkpoint is required to start a fresh Phase B run: "
            "it names the encoder weights to fine-tune."
        )
    return None


def _vocabulary_on_phase_a(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    if args.vocab_path is not None and not phase.requested_phase_b:
        return (
            "Error: --vocab-path has no effect on a Phase A run (no card is "
            "tokenized). Drop the flag."
        )
    return None


def _phase_b_without_vocabulary(args: argparse.Namespace, phase: ScorerPhase) -> str | None:
    if not phase.requested_phase_b or phase.vocab_path is not None:
        return None
    if args.resume is None:
        return (
            "Error: --vocab-path is required to start a fresh Phase B run: it "
            "names the vocabulary the encoder was trained with."
        )
    return (
        f"Error: --resume {args.resume} records no vocabulary; pass --vocab-path "
        "<the vocabulary its encoder was trained with>."
    )


#: The Phase A/B checks, in the order they refuse a run: each returns its
#: refusal, or None.
_PHASE_CHECKS = (
    _phase_b_without_scorer,
    _scorer_checkpoint_on_phase_a,
    _encoder_checkpoint_on_phase_a,
    _resumed_in_other_phase,
    _encoder_checkpoint_on_phase_b_resume,
    _phase_b_kickoff_without_encoder,
    _vocabulary_on_phase_a,
    _phase_b_without_vocabulary,
)


def validate_phase(args: argparse.Namespace, phase: ScorerPhase) -> int | None:
    """Reject Phase A/B flag combinations that are only knowable post-resolution.

    Returns an exit code to propagate, or ``None`` to continue.
    """
    for check in _PHASE_CHECKS:
        refusal = check(args, phase)
        if refusal is not None:
            print(refusal, file=sys.stderr)
            return 2
    return None
