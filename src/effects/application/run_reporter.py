"""What a training run says between its steps, and the tallies it says it from.

One home for every line's wording, and for the counts gathered from the worker
processes that those lines report.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

from effects.application.line_preparation import TruncationLog, log_truncation
from effects.application.shard_plan import NO_TEXT_BUCKET
from effects.application.step_loss import StepLoss, read_back
from effects.application.step_memory import EpochMemory
from effects.application.step_preparation import (
    ShardClosed,
    ShardOpened,
    ShardTask,
    StepPreparer,
    StepReady,
)
from effects.application.train_effect_model import (
    CorpusFacts,
    TrainEffectModelConfig,
)
from effects.application.training_log import (
    format_norms,
    format_parts,
    format_shares,
    format_terms,
)
from effects.application.validation_pass import EpochScores
from effects.domain.rarity import RARITY_BUCKETS
from effects.domain.selection_set import (
    COMPONENTS,
    DEVIANCE,
    deviance_by_head,
    deviance_items_with_errors,
)

logger = logging.getLogger(__name__)


@dataclass
class EpochTally:
    """One epoch's training numbers, summed on the device and read once."""

    running: torch.Tensor
    taken: int = 0
    terms: dict[str, torch.Tensor] = field(default_factory=dict)
    #: Trained records by rarity bucket and by effect family (FR-055).
    buckets: Counter[str] = field(default_factory=Counter)
    families: Counter[str] = field(default_factory=Counter)
    #: The steps' GPU memory, split and unsplit apart.
    memory: EpochMemory = field(default_factory=EpochMemory)

    def add_shares(self, ready: StepReady) -> None:
        self.buckets.update(ready.buckets)
        self.families.update(ready.families)

    def add_step(self, loss: StepLoss) -> None:
        self.running += loss.shipped.detach()
        self.taken += 1
        for term, value in loss.terms.items():
            held = self.terms.get(term)
            self.terms[term] = value.detach() if held is None else held + value.detach()

    @property
    def train_loss(self) -> float:
        return float(self.running) / max(self.taken, 1)

    def mean_terms(self) -> dict[str, float]:
        steps = max(self.taken, 1)
        return {name: value / steps for name, value in read_back(self.terms).items()}


@dataclass
class ShardStats:
    """One shard's training numbers, for the line it logs when it ends."""

    loss: torch.Tensor
    waited: float = 0.0
    batch_waited: float = 0.0
    steps: int = 0
    learning_rate: float = 0.0
    #: The last reported step's loss by field, gradient norms and head terms.
    parts: dict[str, float] = field(default_factory=dict)
    norms: dict[str, float] = field(default_factory=dict)
    heads: dict[str, float] = field(default_factory=dict)
    #: The last optimizer step's norms, still on the device until reported.
    unread_norms: dict[str, torch.Tensor] = field(default_factory=dict)
    #: Host seconds the shard's steps spent issuing each part of the step:
    #: the forward pass with its losses, backward, and the optimizer step
    #: with the weight average. The GPU runs behind the host, which waits
    #: for it inside these only where the GPU's queue is full.
    forward: float = 0.0
    backward: float = 0.0
    optimizer: float = 0.0

    def add_step(self, loss: StepLoss, *, reported: bool) -> None:
        self.loss += loss.shipped.detach()
        self.steps += 1
        if reported:
            self.heads = read_back(loss.terms)
        if loss.parts:
            self.parts = loss.parts.as_dict()


@dataclass(frozen=True)
class ShardOutcome:
    """What a finished shard reports: its task and place in the epoch, how it
    opened, what its steps summed to, and the seconds it trained."""

    task: ShardTask
    of: int
    opened: ShardOpened
    stats: ShardStats
    trained: float


@dataclass(frozen=True)
class EpochOutcome:
    """What a finished epoch reports: its tally and scores, the validation
    floor, the run's best control score after it, and its training seconds."""

    epoch: int
    tally: EpochTally
    scores: EpochScores
    floor: dict[str, float]
    best: float | None
    trained: float = 0.0


class RunReporter:
    """Every line a training run logs between steps, and the tallies those
    lines gather from every process."""

    def __init__(self, config: TrainEffectModelConfig, facts: CorpusFacts) -> None:
        self.config = config
        self.facts = facts
        #: One per run, so a truncated text is reported once (FR-006).
        self.truncations = TruncationLog(
            log_truncation(logger, "train-effect-model"),
        )
        self._rarity_reported = False
        #: Unconverted-script lookups counted by the workers' own sidecar caches.
        self._unresolved_elsewhere: Counter[str] = Counter()

    def run_start(self, seed: int, *, shards: int) -> None:
        logger.info(
            "Seed %d (%s), %d of %d training shards per epoch, drawn across "
            "the corpus.",
            seed,
            "given" if self.config.seed is not None else "drawn; pass "
            f"--seed {seed} to repeat this run",
            min(self.config.shards_per_epoch, shards), shards,
        )
        logger.info("Classes trained: %s", ", ".join(sorted(self.facts.trained_classes)))

    def thin_holdout(self, warning: str | None) -> None:
        """``check_holdout``'s warning on a thin holdout, if it gave one."""
        if warning:
            logger.warning("%s", warning)

    def workers(self, count: int, depth: int) -> None:
        logger.info(
            "Preparing steps in %d worker process(es), up to %d step(s) ahead "
            "each.", count, depth,
        )

    def curriculum(self, epoch: int, fields: int) -> None:
        logger.info(
            "epoch %d enables the sparse field group (%d fields now); "
            "the best control score and the patience start over", epoch, fields,
        )

    def shard_opened(self, opened: ShardOpened) -> None:
        """Say, once per run, how much of a shard the rarity table covers: a
        table matching nothing otherwise looks exactly like a healthy one."""
        if self._rarity_reported or not self._has_rarity_coverage(opened):
            return
        self._rarity_reported = True
        coverage = opened.rarity_coverage
        report = logger.info if coverage.named else logger.warning
        report(
            "Rarity table names %d of this shard's %d distinct ability "
            "text(s) (%.1f%%); the rest weigh by this shard's own game count.",
            coverage.named, coverage.distinct, coverage.percent,
        )

    @staticmethod
    def _has_rarity_coverage(opened: ShardOpened) -> bool:
        return opened.rarity_coverage is not None and bool(opened.trainable)

    def shard_closed(self, closed: ShardClosed) -> None:
        """What a worker's own caches counted, into this process's reports."""
        self._unresolved_elsewhere.update(closed.unresolved)
        for text, keys in closed.truncated:
            self.truncations.note(text, keys)

    def shard(self, outcome: ShardOutcome) -> None:
        task, of, opened = outcome.task, outcome.of, outcome.opened
        stats, trained = outcome.stats, outcome.trained
        name = Path(task.shard).name
        trainable = opened.trainable
        if not trainable:
            logger.info(
                "epoch %d | shard %d/%d %s | no records | skipped",
                task.epoch, task.position, of, name,
            )
            return
        logger.info(
            "epoch %d | shard %d/%d %s | %d records | "
            "%d steps | loss %.4f | lr %.2e | %.1f steps/s | "
            "wait %.1fs, batch wait %.1fs, train %.1fs "
            "(forward %.1fs, backward %.1fs, optimizer %.1fs)%s%s%s",
            task.epoch, task.position, of, name, trainable, task.budget,
            float(stats.loss) / stats.steps if stats.steps else float("nan"),
            stats.learning_rate, task.budget / trained if trained > 0 else float("nan"),
            stats.waited, stats.batch_waited, trained,
            stats.forward, stats.backward, stats.optimizer, format_norms(stats.norms),
            format_parts(stats.parts), format_terms(stats.heads),
        )

    def epoch(self, outcome: EpochOutcome) -> None:
        """The epoch's lines: its losses and gate 1's progress margins on the
        card-disjoint pass, its control score (FR-075) and what scoring it cost
        against ``trained``, the epoch's training seconds (research E2: at most
        a fifth), then what it trained on. ``best`` is the run's best control
        score after this epoch."""
        epoch, tally, scores = outcome.epoch, outcome.tally, outcome.scores
        floor, best, trained = outcome.floor, outcome.best, outcome.trained
        card, game = scores.card, scores.game
        metrics = card.progress()
        logger.info(
            "epoch %d | train %.4f | card-disjoint %.4f | "
            "game-disjoint %.4f | affected F1 %.3f | zone acc %.3f | "
            "deviance %.3f%s",
            epoch, tally.train_loss, card.loss, game.loss,
            metrics.affected_f1, metrics.zone_outcome_accuracy,
            metrics.mean_deviance, format_parts(card.parts, floor),
        )
        logger.info("epoch %d | %s", epoch, format_control(scores.control, best))
        logger.info("epoch %d | %s", epoch, format_deviance(scores.control))
        for line in format_deviance_items(scores.control):
            logger.info("epoch %d | %s", epoch, line)
        logger.info("epoch %d | %s", epoch, format_non_finite(scores.control))
        logger.info(
            "epoch %d | control score scored in %.1fs, %.2f of the epoch's %.0fs of "
            "training (research E2 targets at most 0.2)", epoch, scores.control_seconds,
            scores.control_seconds / trained if trained > 0 else float("nan"), trained,
        )
        logger.info(
            "epoch %d | trained records by rarity bucket: %s%s\n"
            "  by effect family: %s",
            epoch,
            format_shares(tally.buckets, (*RARITY_BUCKETS, NO_TEXT_BUCKET)),
            format_terms(tally.mean_terms()),
            format_shares(tally.families),
        )

    def unresolved(self, preparer: StepPreparer) -> None:
        """Scripts the converted corpus does not hold, asked for by any process."""
        unresolved = preparer.sidecars.join_gaps().unresolved + self._unresolved_elsewhere
        if not unresolved:
            return
        logger.info(
            "%d ability scripts the converted corpus does not hold, "
            "%d lookups so far; those abilities reach the model as no "
            "text. Most asked: %s. A `_token` stem under cardsfolder/ "
            "is a token keyed to the wrong tree — it is the token's own "
            "cast-spell key, which maps to no text either way, while "
            "its ability lines are keyed under tokenscripts/ and do "
            "resolve; an altered-card-scripts/ key is an altered card the tree this "
            "run read has no sidecar for, so the tree is not the one the "
            "corpus was built against.",
            len(unresolved),
            sum(unresolved.values()),
            ", ".join(f"{name} ({hits})" for name, hits in unresolved.most_common(3)),
        )

    def early_stop(self) -> None:
        logger.info(
            "Early stop: %d epochs without a new best control score",
            self.config.patience,
        )


def format_control(control, best: float | None) -> str:
    """Each stratum's four components and score, then the control score and
    the run's best (contracts/cli.md): ``card-disjoint probes 0.412 grids …
    score 0.301 | game-disjoint … | control 0.297 | best 0.310``."""
    parts = []
    for stratum, score in sorted(control.strata.items()):
        values = " ".join(f"{name} {score.components[name]:.3f}" for name in COMPONENTS)
        parts.append(f"{stratum} {values} score {score.score:.3f}")
    shown = "none" if best is None else f"{best:.3f}"
    return " | ".join([*parts, f"control {control.control:.3f}", f"best {shown}"])


def format_non_finite(control) -> str:
    """The readings of each stratum this epoch that were not finite, each
    scored at the floor with its item: ``non-finite readings: card-disjoint 0
    | game-disjoint 3``."""
    parts = [f"{stratum} {score.non_finite}" for stratum, score in sorted(control.strata.items())]
    return "non-finite readings: " + " | ".join(parts)


def format_deviance(control) -> str:
    """The deviance component's items by head, per stratum: each head's mean
    explained deviance over the items it scored and how many
    (contracts/cli.md): ``deviance by head: card-disjoint per_entity 0.312 (38)
    verdict 0.120 (7) created_objects 0.201 (14) | game-disjoint …``; a head
    with no item scored is not shown."""
    parts = []
    for stratum, score in sorted(control.strata.items()):
        shown = " ".join(f"{head} {mean:.3f} ({count})" for head, (mean, count)
                         in deviance_by_head(score.items.get(DEVIANCE, {})).items())
        parts.append(f"{stratum} {shown or 'none'}")
    return "deviance by head: " + " | ".join(parts)


def format_deviance_items(control) -> list[str]:
    """One line per stratum giving every deviance item it scored, by head, as
    ``term value±error``: the item's explained deviance this epoch, clipped
    below at −1 as the head's mean reads it, and its frozen standard error
    (contracts/cli.md): ``deviance items, card-disjoint: per_entity
    affected 0.205±0.012 damage_taken 0.412±0.031 | verdict can_play
    0.300±0.020``; ``none`` for a stratum with no item scored."""
    return [f"deviance items, {stratum}: "
            + (deviance_items_with_errors(score.items.get(DEVIANCE, {}), score.deviance_errors)
               or "none")
            for stratum, score in sorted(control.strata.items())]
