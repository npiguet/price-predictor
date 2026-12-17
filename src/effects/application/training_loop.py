"""The training loop: the optimizer, the epochs and the shards between steps.

The schedule is ``training_schedule``'s pure functions and corpus reading
``train_effect_model``'s; each step's host half is a ``StepPreparer``'s and its device half a
``StepLossComputer``'s, validation is a ``Validator``'s and every line between
steps a ``RunReporter``'s. An epoch is a step count, not a pass over the
corpus, and walks ``--shards-per-epoch`` shards one at a time. Validation,
stopping and the saved checkpoints read the averaged weights
(``weight_average``) once the average has started, and the best checkpoint is the
epoch of the best control score on them (FR-069): the frozen selection set's
selection halves, scored by ``control_score``, which the validator prepares
once at startup.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import torch

from effects.application.control_score import FrozenSelection
from effects.application.denominator_pass import denominator_tasks, loss_denominators
from effects.application.device_step import pieces_of
from effects.application.resume_state import restore_resume, run_seed, save_resume
from effects.application.run_context import (
    RunContext,
    build_run,
    preparer_settings,
)
from effects.application.run_reporter import (
    EpochOutcome,
    EpochTally,
    RunReporter,
    ShardOutcome,
    ShardStats,
)
from effects.application.step_loss import (
    LossRequest,
    StepLossComputer,
    read_back,
    summed_losses,
)
from effects.application.step_memory import EpochMemory
from effects.application.step_preparation import (
    PreparerSettings,
    ShardClosed,
    ShardOpened,
    ShardTask,
    StepPreparer,
    StepReady,
)
from effects.application.step_workers import StepWorkerPool
from effects.application.surface_batching import IDENTITY_TABLE_KEY
from effects.application.train_effect_model import (
    CorpusFacts,
    RunSpec,
    TrainEffectModelConfig,
    check_holdout,
)
from effects.application.training_schedule import (
    MAX_GRAD_NORM,
    Curriculum,
    epoch_shards,
    learning_rate_at,
    steps_per_shard,
)
from effects.application.validation_pass import ValidationSamples, Validator
from effects.infrastructure.effect_model_store import (
    EPOCHS_DIR,
    EffectCheckpoint,
    EffectModelStore,
)
from effects.infrastructure.shard_io import load_shard
from effects.infrastructure.torch_device import default_device
from price_predictor.infrastructure.run_manifest import annotate_run
from price_predictor.infrastructure.torch_training import clip_per_group

logger = logging.getLogger(__name__)

#: What a shard that never opened reports: no records, so no line of steps.
UNOPENED = ShardOpened(trainable=0, rarity_coverage=None)

#: The most prepared steps one worker process may hold queued: room for one
#: shard's steps, capped to bound the shared memory of a run with long shards.
MAX_STEPS_AHEAD = 32

#: Cap on the fraction of CUDA memory the caching allocator may reserve
#: (FR-095). On Windows the driver pages excess reservation out to host RAM
#: rather than raising out-of-memory, so an unbounded allocator makes the run
#: slow instead of failing.
CUDA_MEMORY_FRACTION = 0.9

#: The share of the cap past which the memory the allocator holds unused goes
#: back to the driver after a shard (``TrainingLoop._release_cache``). Below
#: it the hand-back costs the next shard a fresh allocation of every block,
#: about 270 at the gen-3 sizes, and 5% of its steps' time.
RELEASE_AT = 0.8

GIB = 2.0 ** 30


class EpochPlan(NamedTuple):
    """One epoch's shard tasks in the drawn order, and how many shards were
    drawn: a shard given no steps gets no task."""

    drawn: int
    tasks: list[ShardTask]


def reports_now(*, index: int, budget: int) -> bool:
    """Whether the step at zero-based ``index`` reads its numbers back: only a
    shard's last, since each read is a device synchronization."""
    return index + 1 >= budget


def local_steps(task: ShardTask, preparer: StepPreparer, *, pin: bool) -> Iterator:
    """One shard's messages prepared in this process, the shard read on the
    first message and released with the generator."""
    yield from preparer.shard_steps(task, load_shard(task.shard), pin=pin)


def _timed(steps, task: ShardTask, of: int):
    """Each of a shard's messages with how long it was waited for."""
    while True:
        waiting = time.perf_counter()
        try:
            message = next(steps, None)
        except Exception:
            logger.error(
                "epoch %d | shard %d/%d %s | preparing it failed",
                task.epoch, task.position, of, Path(task.shard).name,
            )
            raise
        if message is None:
            return
        yield message, time.perf_counter() - waiting


def relation_tables(predictor) -> dict[str, list[torch.Tensor]]:
    """Every layer's relation key and value tables, as trained parameters
    (the value tables only under relation values on)."""
    tables: dict[str, list[torch.Tensor]] = {"rel_k_norm": [], "rel_v_norm": []}
    for name, param in predictor.named_parameters():
        for table in ("rel_k", "rel_v"):
            if name.endswith(f".{table}"):
                tables[f"{table}_norm"].append(param)
    return {name: params for name, params in tables.items() if params}


def _table_norms(tables: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Each table set's pre-clip gradient norm, left on the device (FR-067)."""
    norms = {}
    for name, params in tables.items():
        grads = [p.grad for p in params if p.grad is not None]
        if grads:
            norms[name] = torch.nn.utils.get_total_norm(grads)
    return norms


def _optimizer_step(optimizer, tables=None) -> dict[str, torch.Tensor]:
    """Clip each group, step and zero; the pre-clip norms unread, since each
    read stalls until the GPU drains. The relation tables' norms are taken
    before the clip and reported beside the groups; the predictor group's norm
    still includes them."""
    table_norms = _table_norms(tables) if tables else {}
    norms = clip_per_group(optimizer, max_norm=MAX_GRAD_NORM, read=False)
    norms = {**norms, **table_norms}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norms


@dataclass(frozen=True)
class CorpusInputs:
    """What a run reads off its curated corpus: its facts, the training shards
    and validation samples it names, the hashes of the tokenizer files and the
    frozen selection set the control score is built from (a run without one is
    refused at startup)."""

    facts: CorpusFacts
    training_shards: Sequence[Path]
    validation_samples: Mapping[str, Path]
    tokenizer_hashes: Mapping[str, str]
    selection: FrozenSelection | None = None


@dataclass(frozen=True)
class EpochScope:
    """What every shard and step of one epoch trains against: the run, the
    epoch's tally and how many shards the epoch drew."""

    run: RunContext
    tally: EpochTally
    drawn: int


class TrainingLoop:
    """Owns one training run end to end: builds it, then trains, validates,
    reports and saves each epoch through its three collaborators."""

    def __init__(self, config: TrainEffectModelConfig, *, corpus: CorpusInputs) -> None:
        self.config = config
        facts = corpus.facts
        #: The corpus's frozen selection set and its strata's readers, which the
        #: control score is built from; a run without one is refused at startup.
        self.selection = corpus.selection
        self._relation_tables: dict[str, list[torch.Tensor]] | None = None
        #: Processes preparing steps; 0 prepares them in this one. Not a
        #: training setting: it moves where the host half runs, not what it
        #: computes.
        self.prefetch_workers = max(int(config.prefetch_workers), 0)
        if corpus.selection is not None:
            facts = replace(facts, selection_set_digest=corpus.selection.digest)
        self.training_shards = list(corpus.training_shards)
        self.validation_samples = dict(corpus.validation_samples)
        self.spec = RunSpec(
            config, facts,
            run_seed(config),
            corpus.tokenizer_hashes,
        )
        torch.manual_seed(self.spec.seed)
        self.device = default_device()
        #: The device half of every step, training's and validation's.
        self.losses = StepLossComputer(config, self.device)
        self.validator = Validator(config, self.device, self.losses)
        self.reporter = RunReporter(config, facts)
        self.curriculum = Curriculum(config.curriculum_epoch)
        #: The learning rate's ramp at the curriculum switch; None for none.
        self.rewarm = self.curriculum.rewarm(
            steps_per_epoch=config.steps_per_epoch, steps=config.curriculum_rewarm_steps,
        )
        self._record_seed_and_device()

    def _record_seed_and_device(self) -> None:
        """The seed (drawn from the OS when ``--seed`` is omitted) and the
        device, in the run's ``run.json`` entry as well as the console log."""
        annotate_run(
            self.config.resolved_model_output(), seed=self.spec.seed, device=str(self.device),
        )

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def execute(self) -> int:
        samples = ValidationSamples.load(self.validation_samples)
        self.reporter.run_start(self.spec.seed, shards=len(self.training_shards))
        # Raises on an empty card-disjoint stratum (FR-088b); the gate-1 slice
        # is the build's count, not this run's.
        self.reporter.thin_holdout(check_holdout(
            card_disjoint_records=len(samples.card_disjoint),
            unique_text_records=self.spec.facts.gate_one_records,
        ))
        self._cap_cuda_memory()
        settings = preparer_settings(self.spec)
        run = build_run(
            self.spec, StepPreparer(settings, truncations=self.reporter.truncations),
            device=self.device,
        )
        first_epoch = restore_resume(run) if self.config.resume else 1
        if first_epoch is None:
            return 0
        self._use_denominators(run)

        run.pool = self._start_workers(settings, run, first_epoch=first_epoch)
        try:
            self._run_epochs(run, samples, first_epoch)
        finally:
            self._close_pool(run)
        return self._exit_code(run)

    def _use_denominators(self, run: RunContext) -> None:
        """Hand the device half the run's loss denominators, computing them
        first when a resume did not restore them."""
        if run.loss_denominators is None:
            run.loss_denominators = self._loss_denominators(run)
        self.losses.use_denominators(run.loss_denominators)

    def _run_epochs(
        self, run: RunContext, samples: ValidationSamples, first_epoch: int,
    ) -> None:
        # After the workers start, so they prepare the first epoch's steps
        # while this process prepares the control score's cache.
        self.validator.prepare(run, self.selection,
                               rule_outputs=self.spec.facts.rule_outputs)
        for epoch in range(first_epoch, self.config.epochs + 1):
            if self._run_epoch(epoch, run, samples):
                break

    @staticmethod
    def _close_pool(run: RunContext) -> None:
        if run.pool is not None:
            run.pool.close()

    def _loss_denominators(self, run: RunContext):
        """The startup pre-pass's denominators, over training steps prepared
        as an epoch's are."""
        tasks = denominator_tasks(
            self.training_shards, seed=self.spec.seed,
            steps_per_epoch=self.config.steps_per_epoch,
            shards_per_epoch=self.config.shards_per_epoch,
        )
        return loss_denominators(
            run.preparer, tasks, floor=self.config.deviance_floor, read=load_shard,
        )

    def _exit_code(self, run: RunContext) -> int:
        """1 when no epoch set a best control score, so no checkpoint was
        written for this run's objective; ``resume.pt`` stays for a resume."""
        if run.stopper.best_score is not None:
            return 0
        logger.error(
            "The run ended with no best epoch: no epoch past the averaged weights' "
            "start (step %d of %d) had a finite control score, so no checkpoint "
            "was written for the current field set. Train longer, or resume.",
            run.step, run.average.start,
        )
        return 1

    def _cap_cuda_memory(self) -> None:
        if self.is_cuda:
            torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION)

    def _run_epoch(
        self, epoch: int, run: RunContext, samples: ValidationSamples,
    ) -> bool:
        """Train, validate, report and save one epoch; True when it stops the run."""
        # Drops a partial --grad-accum accumulation the last epoch left staged,
        # so it never crosses into a different objective.
        run.optimizer.zero_grad(set_to_none=True)
        tally = EpochTally(running=torch.zeros((), device=self.device))
        if self.curriculum.resets_at(epoch):
            # The field set changes here, so no earlier score compares (research T5,
            # FR-069): the best control score and the patience start over.
            run.stopper.reset()
            self.reporter.curriculum(epoch, len(run.fields[epoch]))
        started = time.perf_counter()
        self._train_epoch(epoch, run, tally)
        trained = time.perf_counter() - started
        self._log_peak_memory(epoch, tally.memory)
        run.average.at_epoch_end(run.step)
        # An epoch ending before the average starts (warmup's end, or one
        # epoch past the curriculum switch) is validated on the current
        # weights and is no best candidate.
        with run.average.applied() as averaged:
            scores = self.validator.epoch(run, samples, run.fields[epoch])
            best = self._save_epoch(epoch, run, scores.control.control, averaged=averaged)
            self.reporter.epoch(EpochOutcome(
                epoch, tally, scores, self.validator.floor.floor,
                best=run.stopper.best_score, trained=trained,
            ))
            self.reporter.unresolved(run.preparer)
        save_resume(run, epoch, best=best)
        if run.stopper.should_stop:
            self.reporter.early_stop()
        return run.stopper.should_stop

    def _train_epoch(self, epoch: int, run: RunContext, tally: EpochTally) -> None:
        plan = self._epoch_plan(epoch, run)
        scope = EpochScope(run, tally, plan.drawn)
        for task in plan.tasks:
            steps = (
                local_steps(task, run.preparer, pin=self.is_cuda)
                if run.pool is None else run.pool.shard()
            )
            self._train_on_shard(task, steps, scope)
            self._release_cache()
        if run.pool is not None and epoch < self.config.epochs:
            # Queued before validation so the workers prepare while this
            # process validates; nothing validation decides changes them.
            for task in self._epoch_plan(epoch + 1, run).tasks:
                run.pool.submit(task)

    def _save_epoch(
        self, epoch: int, run: RunContext, control_score: float, *, averaged: bool,
    ) -> bool:
        """Save what the epoch earned, with the weights it was scored on; True
        when its control score set a new best, whose checkpoint is the run's
        one best (FR-069). An epoch that is no best ``candidate`` leaves the
        stopper alone, so it counts toward no patience. A file under
        ``epochs/`` records the epoch's own score and whether its weights are
        the averaged ones (``averaged``)."""
        best = averaged and run.stopper.update(control_score)
        if best or self.config.save_every_epoch:
            checkpoint = replace(
                self._checkpoint(epoch, run),
                control_score=control_score, averaged=averaged,
            )
            output = self.config.resolved_model_output()
            if best:
                EffectModelStore(output).save(checkpoint)
            if self.config.save_every_epoch:
                EffectModelStore(output / EPOCHS_DIR).save_epoch(checkpoint)
        return best

    def _checkpoint(self, epoch: int, run: RunContext) -> EffectCheckpoint:
        return EffectCheckpoint(
            encoder_config=run.encoder_config,
            predictor_config=run.predictor_config,
            encoder_state=run.encoder.state_dict(),
            predictor_state=run.predictor.state_dict(),
            provenance=self.spec.facts.provenance(self.config, self.spec.tokenizer_hashes),
            variant=self.config.variant,
            epoch=epoch,
            extra=(
                {IDENTITY_TABLE_KEY: run.identity_table.state()}
                if run.identity_table is not None else {}
            ),
            cards_folders=tuple(str(folder) for folder in self.config.cards_folders),
            training_settings=dict(run.training_settings),
            loss_denominators=(
                {} if run.loss_denominators is None else run.loss_denominators.as_dict()
            ),
            best_control_score=run.best_control_score,
            rule_map_digest=self.spec.facts.rule_map_digest,
            selection_set_digest=self.spec.facts.selection_set_digest or None,
        )

    def _epoch_plan(self, epoch: int, run: RunContext) -> EpochPlan:
        """One epoch's plan. Every task keeps its drawn ``position``, which
        seeds its generators, whether or not the shards before it got steps."""
        shards = epoch_shards(
            self.training_shards, epoch=epoch,
            per_epoch=self.config.shards_per_epoch, seed=self.spec.seed,
        )
        allocation = steps_per_shard(self.config.steps_per_epoch, len(shards))
        return EpochPlan(len(shards), [
            ShardTask(
                shard=Path(shard), epoch=epoch, position=position,
                budget=budget, fields=run.fields[epoch],
                halve_steps_over_gib=self.config.halve_steps_over_gib,
            )
            for position, (shard, budget) in enumerate(
                zip(shards, allocation), start=1,
            )
            if budget > 0
        ])

    def _start_workers(
        self, settings: PreparerSettings, run: RunContext, *, first_epoch: int,
    ) -> StepWorkerPool | None:
        """The step-preparing processes, with ``first_epoch`` queued; None for
        none. Each may hold one shard's steps ahead, or the workers whose
        shards come later would fill their queues and stop."""
        if self.prefetch_workers <= 0 or not self.training_shards:
            return None
        drawn = min(self.config.shards_per_epoch, len(self.training_shards))
        depth = min(
            max(steps_per_shard(self.config.steps_per_epoch, drawn), default=1),
            MAX_STEPS_AHEAD,
        )
        self.reporter.workers(self.prefetch_workers, depth)
        pool = StepWorkerPool(
            settings, workers=self.prefetch_workers, depth=max(depth, 1),
            pin=self.is_cuda,
        )
        try:
            for task in self._epoch_plan(first_epoch, run).tasks:
                pool.submit(task)
        except BaseException:
            pool.close()
            raise
        return pool

    def _release_cache(self) -> None:
        """Hand the GPU memory the allocator holds unused back to the driver
        after a shard whose reservation passed :data:`RELEASE_AT` of the cap.
        Batch shapes vary, so the reserved blocks fragment; without the
        hand-back the reservation reaches the cap, where each allocation that
        fits no free block waits for the GPU, frees every unused block and
        retries."""
        if not self.is_cuda:
            return
        cap = CUDA_MEMORY_FRACTION * torch.cuda.get_device_properties(self.device).total_memory
        if torch.cuda.memory_reserved(self.device) > RELEASE_AT * cap:
            torch.cuda.empty_cache()

    def _log_peak_memory(self, epoch: int, memory: EpochMemory) -> None:
        """The GPU memory the epoch's training steps peaked at, allocated and
        reserved by the allocator, against the process's cap; how many steps
        were split under ``--halve-steps-over-gib``, the allocated peak over the
        unsplit and the split steps apart, and the largest estimate an
        unsplit step had."""
        if not self.is_cuda:
            return
        total = torch.cuda.get_device_properties(self.device).total_memory
        logger.info(
            "Epoch %d GPU memory peak: %.2f GiB allocated, %.2f GiB reserved, "
            "cap %.2f GiB; %d step(s) halved (--halve-steps-over-gib %s): %s allocated "
            "over the whole steps, %s over the halved; largest whole-step estimate %s",
            epoch, max(memory.unsplit_peak, memory.split_peak) / GIB,
            memory.reserved_peak / GIB, CUDA_MEMORY_FRACTION * total / GIB,
            memory.split, self.config.halve_steps_over_gib,
            _gib(memory.unsplit_peak), _gib(memory.split_peak),
            "none" if memory.largest_unsplit_estimate is None
            else f"{memory.largest_unsplit_estimate:.2f} GiB",
        )

    def _step_peaks(self) -> tuple[int, int] | None:
        """The allocator's peak allocated and reserved bytes since the step's
        start, on CUDA: host-side counters, read with no device sync."""
        if not self.is_cuda:
            return None
        stats = torch.cuda.memory_stats(self.device)
        return stats["allocated_bytes.all.peak"], stats["reserved_bytes.all.peak"]

    def _train_on_shard(self, task: ShardTask, steps: Iterator, scope: EpochScope) -> None:
        """Take ``task.budget`` steps on one shard.

        ``steps`` yields a ``ShardOpened``, each step's ``StepReady``, and
        from a worker a ``ShardClosed``. The line's ``wait`` is the time to
        the opening message; ``batch wait`` is the steps' wait for their
        preparation.
        """
        run, tally, of = scope.run, scope.tally, scope.drawn
        stats = ShardStats(loss=torch.zeros((), device=self.device))
        started = time.perf_counter()
        opened = UNOPENED
        index = 0
        try:
            for message, elapsed in _timed(steps, task, of):
                match message:
                    case ShardOpened():
                        stats.waited += elapsed
                        started = time.perf_counter()
                        opened = message
                        self.reporter.shard_opened(message)
                    case ShardClosed():
                        self.reporter.shard_closed(message)
                    case StepReady():
                        stats.batch_waited += elapsed
                        stats.learning_rate = self._set_learning_rate(run)
                        tally.add_shares(message)
                        # Decided before the forward pass, which is when the
                        # per-field decomposition has to be asked for.
                        due = reports_now(index=index, budget=task.budget)
                        index += 1
                        self._train_step(message, scope, stats, due)
                    case _:
                        raise TypeError(f"unexpected shard message {type(message).__name__}")
        finally:
            steps.close()
        self.reporter.shard(ShardOutcome(
            task, of, opened, stats, trained=time.perf_counter() - started,
        ))

    def _set_learning_rate(self, run: RunContext) -> float:
        rate = learning_rate_at(
            run.step, warmup=run.warmup, scale=self.config.lr_scale, rewarm=self.rewarm,
        )
        for group in run.optimizer.param_groups:
            group["lr"] = rate
        return rate

    def _train_step(
        self, ready: StepReady, scope: EpochScope, stats: ShardStats, due: bool,
    ) -> None:
        """One step's device half: forward and backward, for each piece of a
        split step one after the other at the same step, and the optimizer on
        the accumulation boundary."""
        run, tally = scope.run, scope.tally
        pieces = pieces_of(ready.prepared)
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        losses = []
        for piece in pieces:
            started = time.perf_counter()
            computed = self.losses.device_loss(
                piece.step, run, run.training,
                LossRequest(step=run.step, report_parts=due, share=piece.share),
            )
            forward_done = time.perf_counter()
            (computed.total / self.config.grad_accum).backward()
            stats.forward += forward_done - started
            stats.backward += time.perf_counter() - forward_done
            losses.append(computed)
        computed = summed_losses(losses)
        backward_done = time.perf_counter()
        # Counted within the epoch, not by run.step: each epoch drops any
        # partial accumulation, so the run's step would misplace boundaries.
        if (tally.taken + 1) % self.config.grad_accum == 0:
            if self._relation_tables is None:
                self._relation_tables = relation_tables(run.predictor)
            stats.unread_norms = _optimizer_step(run.optimizer, self._relation_tables)
            run.average.after_optimizer_step(run.step + 1)
        stats.optimizer += time.perf_counter() - backward_done
        if due:
            stats.norms = read_back(stats.unread_norms)
        tally.memory.add(split=len(pieces) > 1, estimate=ready.estimate,
                         peaks=self._step_peaks())
        tally.add_step(computed)
        stats.add_step(computed, reported=due)
        run.step += 1


def _gib(peak: int) -> str:
    """A peak in GiB at two decimals; ``none`` where no step of its kind ran."""
    return f"{peak / GIB:.2f} GiB" if peak else "none"
