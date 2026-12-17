"""``resume.pt``: everything an interrupted training run needs to continue.

Not a checkpoint: it keeps what a checkpoint drops. Every draw is seeded by
``(seed, epoch, position, step)``, so no other state needs saving, and a resume
under different settings is refused: the run's settings, the dict every
checkpoint records too, compared but for the flags whose field declares that a
resume may change them (``run_settings``).
"""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING

import torch

from effects.application.run_settings import compared_settings, warned_on_resume
from effects.application.train_effect_model import TrainEffectModelConfig
from effects.application.training_schedule import StopperStateError
from effects.domain.loss_denominators import LossDenominators
from effects.domain.settings_shape import SettingsShapeError, require_settings_shape
from effects.infrastructure.effect_model_store import (
    RESUME_BEST_NAME,
    RESUME_NAME,
    ResumeMismatchError,
    load_resume_state,
    resume_mismatches,
    save_resume_state,
)
from price_predictor.infrastructure.torch_checkpoint import copy_atomically

if TYPE_CHECKING:
    from effects.application.run_context import RunContext

logger = logging.getLogger(__name__)

#: What ``resume.pt`` holds, every member required: ``encoder`` and
#: ``predictor`` are the ability encoder's and the effect predictor's weights.
RESUME_MEMBERS: tuple[str, ...] = (
    "epoch", "step", "warmup", "settings", "encoder", "predictor", "identity_table",
    "optimizer", "stopper", "noise", "loss_denominators", "weight_average",
    "best_control_score", "rng",
)


def run_seed(config: TrainEffectModelConfig) -> int:
    """The seed every draw of the run uses: ``--seed``; else, on a resume, the
    one ``resume.pt`` records (a resume compares it, so a drawn one could never
    match); else one drawn from the OS."""
    if config.seed is not None:
        return config.seed
    if config.resume:
        state = load_resume_state(config.resolved_model_output())
        return state["settings"]["seed"]
    return random.SystemRandom().getrandbits(32)


def settings_mismatches(saved: dict, current: dict) -> list[str]:
    """Every compared setting whose value differs between a resume file's
    settings and this run's: every one recorded but the flags whose field
    declares that a resume may change them."""
    return resume_mismatches(
        compared_settings(saved, TrainEffectModelConfig),
        compared_settings(current, TrainEffectModelConfig),
    )


def carry_steps(state: dict, run: RunContext) -> None:
    """Set ``run``'s step, warmup and averaged weights' start from ``state``,
    in this run's training steps. A resume may change --steps-per-epoch
    (splitting each step under --grad-accum, say), and the three count
    training steps: carried over, the re-warm and the schedule fall where
    the saved run had them. The run that started fixed its warmup from its
    own --epochs, which a resume may change; the average's start follows
    from it and the curriculum's flags, as the re-warm does from the step."""
    per_step = run.spec.config.steps_per_epoch / state["settings"]["steps_per_epoch"]
    run.step = round(state["step"] * per_step)
    run.fix_warmup(round(state["warmup"] * per_step))
    run.average.rescale_steps(per_step)


def warned_changes(saved: dict, current: dict) -> list[str]:
    """Every setting a resume may change with a warning whose value differs
    between a resume file's settings and this run's."""
    warned = warned_on_resume(TrainEffectModelConfig)
    return resume_mismatches(
        {name: value for name, value in saved.items() if name in warned},
        {name: value for name, value in current.items() if name in warned},
    )


def _require_members(state: dict) -> None:
    """Refuse a resume file missing a member of :data:`RESUME_MEMBERS`, by its
    name, naming the keys it holds that no member reads."""
    missing = [name for name in RESUME_MEMBERS if name not in state]
    if missing:
        unread = sorted(state.keys() - set(RESUME_MEMBERS))
        raise ResumeMismatchError(
            f"The resume file holds no {', '.join(missing)}"
            + (f" (it holds {', '.join(unread)}, which this code does not read)" if unread else "")
            + ": it was written by another version of the trainer; train from scratch."
        )


def _require_same_settings(saved: dict, run: RunContext) -> None:
    """Refuse a resume file recording its settings in the old shape, by name,
    or under other settings than this run's."""
    try:
        require_settings_shape(saved, holder="resume file")
    except SettingsShapeError as error:
        raise ResumeMismatchError(str(error)) from error
    mismatches = settings_mismatches(saved, run.training_settings)
    if (saved.get("api_weight", 0.0) > 0.0) != (run.training_settings.get("api_weight", 0.0) > 0.0):
        mismatches.append(
            "api_weight: the script-API head trains in one run and not the other, "
            f"resume file {saved.get('api_weight')!r}, this run "
            f"{run.training_settings.get('api_weight')!r}"
        )
    if mismatches:
        raise ResumeMismatchError(
            "The resume file was written under other settings: " + "; ".join(mismatches)
        )
    for change in warned_changes(saved, run.training_settings):
        logger.warning("Resuming under a changed setting: %s.", change)


def save_resume(run: RunContext, epoch: int, *, best: bool = False) -> None:
    """Everything the next epoch needs, written once the epoch is scored,
    training-only heads included."""
    directory = run.spec.config.resolved_model_output()
    save_resume_state(directory, {
        "epoch": epoch,
        "step": run.step,
        "warmup": run.warmup,
        "settings": dict(run.training_settings),
        "encoder": run.encoder.state_dict(),
        "predictor": run.predictor.state_dict(),
        "identity_table": (
            run.identity_table.state_dict()
            if run.identity_table is not None else None
        ),
        "optimizer": run.optimizer.state_dict(),
        "stopper": run.stopper.state_dict(),
        "noise": run.noise.state_dict(),
        "loss_denominators": (
            None if run.loss_denominators is None else run.loss_denominators.as_dict()
        ),
        # ``state`` None before the average's start: the resumed run starts
        # it there, as this one would have.
        "weight_average": run.average.state_dict(),
        # The stopper's own best, recorded under its data-model name too.
        "best_control_score": run.best_control_score,
        "rng": {
            "cpu": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None
            ),
        },
    })
    if best:
        # The best epoch's own resume state, so a later run can continue
        # from the best epoch rather than the last one (FR-063f).
        copy_atomically(directory / RESUME_NAME, directory / RESUME_BEST_NAME)


def require_optimizer_groups(saved: dict, optimizer: torch.optim.Optimizer) -> None:
    """Refuse a resume file whose optimizer holds other groups than this run's
    (other group names, or the weight decay not split off the biases, gains
    and tables), by name instead of torch's group-count error or a silent
    load under the file's group names."""
    def shape(groups) -> list[tuple]:
        return [(g.get("name"), g.get("weight_decay"), len(g["params"])) for g in groups]

    if shape(saved["param_groups"]) != shape(optimizer.param_groups):
        raise ResumeMismatchError(
            "The resume file's optimizer groups (name, weight decay, parameters) "
            f"{shape(saved['param_groups'])} differ from this run's "
            f"{shape(optimizer.param_groups)}: it was written by another version "
            "of the trainer; train from scratch."
        )


def _restore_modules(state: dict, run: RunContext) -> None:
    """Weights and optimizer, after the optimizer's groups are checked."""
    run.encoder.load_state_dict(state["encoder"])
    run.predictor.load_state_dict(state["predictor"])
    if run.identity_table is not None and state["identity_table"] is not None:
        run.identity_table.load_state_dict(state["identity_table"])
    require_optimizer_groups(state["optimizer"], run.optimizer)
    run.optimizer.load_state_dict(state["optimizer"])


def _restore_stopper(state: dict, run: RunContext) -> None:
    try:
        run.stopper.load_state_dict(state["stopper"])
    except StopperStateError as error:
        raise ResumeMismatchError(f"The resume file cannot continue: {error}") from error


def _restore_rng(rng: dict) -> None:
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def restore_resume(run: RunContext) -> int | None:
    """The first epoch to train, with ``run`` where it left off; None when
    nothing is left. Raises ``ResumeMismatchError`` for a resume file written
    under other settings."""
    state = load_resume_state(run.spec.config.resolved_model_output())
    _require_members(state)
    _require_same_settings(state["settings"], run)
    _restore_modules(state, run)
    _restore_stopper(state, run)
    run.noise.load_state_dict(state["noise"], run.device)
    # Reused, never recomputed: the run divides by one set of numbers (FR-062).
    denominators = state.get("loss_denominators")
    run.loss_denominators = (
        None if denominators is None else LossDenominators.from_dict(denominators)
    )
    run.average.load_state_dict(state.get("weight_average"))
    _restore_rng(state["rng"])
    epoch = state["epoch"]
    carry_steps(state, run)
    # Recomputed under this run's patience rather than read from the file, so
    # a run that stopped early continues when given more patience, or none
    # (FR-063f).
    if run.stopper.should_stop or epoch >= run.spec.config.epochs:
        logger.info(
            "The resume file records a finished run (epoch %d); nothing to "
            "resume.", epoch,
        )
        return None
    logger.info(
        "Resuming after epoch %d, step %d: best control score %.4f, %d "
        "epoch(s) since.", epoch, run.step, run.stopper.best,
        run.stopper.since_best,
    )
    return epoch + 1
