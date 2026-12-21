"""A training run's control score prepared one stratum per spawned process.

The control score's cache is two strata's halves, each read and prepared once
at startup (``control_stratum.prepare_stratum``) on one core: in process, the
second waits on the first. Each worker here rebuilds the run's scoring source
from the preparer's settings (:class:`StepScoringRecipe`), so it prepares what
the training process would; it hands its stratum's cache back through a file
(a cache is gigabytes of tensors, which a pipe would copy and, under torch's
reductions, map one at a time), and its log lines and truncated texts back
through a queue, so both reach the run's log as they would in process.

With ``--control-score-cache``, the files are kept (:class:`_CacheEntry`) and
a later start loads them, a training run's resume or another run on the same
corpus: preparing both strata is most of an hour. An entry is found by its key
(:func:`_entry_key`): :data:`PREPARATION_VERSION`, the selection set, every
recorded setting but those preparation never reads (:data:`NOT_PREPARATION`),
the field sets, mask, scope and rule outputs. A change to the model, the
losses or the loop leaves the key alone; a change to what preparation
produces bumps the version, which ``test_control_workers.py`` pins against a
fingerprint of the fixture's prepared tensors.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import pickle
import queue
import shutil
import tempfile
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from logging.handlers import QueueHandler
from pathlib import Path
from typing import TYPE_CHECKING

from effects.application.control_stratum import (
    HalfScope,
    ScoringSource,
    StratumCache,
    StratumPlan,
    prepare_stratum,
)
from effects.application.step_workers import POLL_SECONDS, exit_with_parent, portable

if TYPE_CHECKING:
    from effects.application.line_preparation import TruncationLog
    from effects.application.step_preparation import PreparerSettings, StepPreparer
    from effects.application.stratum_records import StratumReader
    from effects.domain.output_layout import FieldSpec
    from effects.domain.selection_set import SelectionSet

logger = logging.getLogger(__name__)

#: How long the training process waits for a dead worker's last message.
LAST_MESSAGE_SECONDS = 10.0

#: Recorded settings the control score's preparation never reads, left out of
#: a cache entry's key so a run varying them reuses it. The seed is one: two
#: seeds prepare the same tensors (the scoring stream draws nothing). A
#: setting missing here only costs a needless preparation.
NOT_PREPARATION = frozenset({
    "seed", "ema_epochs", "e_noise", "encoder_layers", "encoder_d_model",
    "relation_values", "lr_scale", "save_every_epoch", "curriculum_rewarm_steps",
    "grad_accum", "batch_size", "steps_per_epoch", "shards_per_epoch",
    "prefetch_workers", "epochs", "patience", "resume", "stratum_weight",
    "deviance_floor", "halve_steps_over_gib",
})

#: What the control score's preparation produces, in a kept entry's key:
#: bumped by any change to the prepared chunks or steps (their records,
#: requests, targets or layout), so every kept entry is prepared again.
#: ``test_control_workers.py`` pins it to a fingerprint of the fixture's
#: prepared tensors.
PREPARATION_VERSION = 6


@dataclass(frozen=True)
class StepScoringRecipe:
    """A training run's scoring source, as its preparer's ``settings``, every
    field set its epochs score and each rule's effective outputs: built on the
    training process's preparer (:meth:`source`) or on a worker's twin."""

    settings: PreparerSettings
    fields: tuple[tuple[FieldSpec, ...], ...]
    rule_outputs: Mapping[str, tuple[str, ...]]

    def source(self, preparer: StepPreparer) -> ScoringSource:
        from effects.domain.grid_edits import GridEdits

        return ScoringSource(preparer, list(self.fields), self.rule_outputs,
                             editor=GridEdits(preparer.scoring_batcher()))


@dataclass(frozen=True)
class StratumWorkers:
    """Prepares each stratum in a process of its own from ``recipe``; each
    text a worker truncates is noted in ``truncations``, the training
    process's log, as the training process's preparer notes its own."""

    recipe: StepScoringRecipe
    truncations: TruncationLog
    #: Where prepared control scores are kept (``--control-score-cache``);
    #: None keeps none.
    cache: Path | None = None

    def prepare(self, selection: SelectionSet, readers: Mapping[str, StratumReader],
                plan: StratumPlan) -> dict[str, StratumCache]:
        """Every stratum of ``readers`` prepared under ``plan``, as
        :func:`prepare_stratum` prepares it in process, or loaded from the
        cache where an entry's key matches. A worker's exception is
        raised here, itself where it survives pickling."""
        if self.cache is None:
            with tempfile.TemporaryDirectory(prefix="control-score-") as scratch:
                return self._prepared(selection, readers, plan, Path(scratch))
        entry = _CacheEntry.of(self.cache, _entry_key(self.recipe, selection, plan))
        kept = entry.load(sorted(readers))
        if kept is not None:
            return kept
        partial = entry.partial()
        try:
            caches = self._prepared(selection, readers, plan, partial)
            entry.keep(partial)
        finally:
            shutil.rmtree(partial, ignore_errors=True)
        return caches

    def _prepared(self, selection: SelectionSet, readers: Mapping[str, StratumReader],
                  plan: StratumPlan, directory: Path):
        """Each stratum prepared by a worker writing its cache under
        ``directory``."""
        context = multiprocessing.get_context("spawn")
        messages = context.Queue()
        processes = {}
        try:
            for stratum in sorted(readers):
                job = _Job(self.recipe, selection, stratum, readers[stratum], plan.union,
                           plan.mask, plan.scope, directory / f"{stratum}.pickle")
                process = context.Process(
                    target=_prepare, args=(job, messages),
                    name=f"control-score-{stratum}", daemon=True)
                process.start()
                processes[stratum] = process
            logger.info("Control score: %d strata prepared side by side, a process each.",
                        len(processes))
            return self._collect(messages, processes, directory)
        finally:
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
                process.join()

    def _collect(self, messages, processes: dict, directory: Path):
        caches: dict[str, StratumCache] = {}
        while len(caches) < len(processes):
            message = _next_message(messages, processes, caches)
            if isinstance(message, logging.LogRecord):
                logging.getLogger(message.name).handle(message)
            elif isinstance(message, _Failed):
                raise message.exception()
            else:
                caches[message.stratum] = self._received(message, directory)
        return caches

    def _received(self, message: _Prepared, directory: Path) -> StratumCache:
        """A worker's announced stratum: its truncated texts noted, its cache
        read back from its file under ``directory``."""
        for text, keys in message.truncated:
            self.truncations.note(text, keys)
        with (directory / f"{message.stratum}.pickle").open("rb") as file:
            return pickle.load(file)


def _entry_key(recipe: StepScoringRecipe, selection: SelectionSet, plan: StratumPlan) -> dict:
    """What a kept control score is found by, as JSON values."""
    from effects.application.run_settings import recorded_settings

    settings = recipe.settings
    return json.loads(json.dumps({
        "preparation_version": PREPARATION_VERSION,
        "selection_set": selection.digest,
        "settings": {name: value for name, value in recorded_settings(settings.config).items()
                     if name not in NOT_PREPARATION},
        "api_types": list(settings.api_types),
        "param_keys": list(settings.param_keys),
        # Each distinct field set once: a set per epoch would make the key,
        # and so a kept score, depend on --epochs, which preparation never reads.
        "fields": [list(names) for names in dict.fromkeys(
            tuple(spec.name for spec in fields) for fields in recipe.fields)],
        "union": [spec.name for spec in plan.union],
        "mask": plan.mask,
        "half": str(plan.scope.half),
        "components": list(plan.scope.components),
        "rule_outputs": {rule: list(outputs) for rule, outputs
                         in sorted(recipe.rule_outputs.items())},
    }, sort_keys=True, default=str))


@dataclass(frozen=True)
class _CacheEntry:
    """One kept control score: ``key.json`` (its key, when it was
    prepared) and each stratum's pickled cache, in a directory named by the
    key's hash."""

    directory: Path
    key: dict

    @classmethod
    def of(cls, cache: Path, key: dict) -> _CacheEntry:
        name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        return cls(Path(cache) / f"control-score-{name}", key)

    def load(self, strata: list[str]) -> dict[str, StratumCache] | None:
        """Each stratum's kept cache, or None, logged, where none is kept."""
        manifest = self.directory / "key.json"
        if not manifest.exists():
            logger.info("Control score: none kept under %s for this run; preparing it.",
                        self.directory)
            return None
        kept = json.loads(manifest.read_text(encoding="utf-8"))
        started = time.monotonic()
        caches = {}
        for stratum in strata:
            with (self.directory / f"{stratum}.pickle").open("rb") as file:
                caches[stratum] = pickle.load(file)
        logger.info("Control score: loaded from %s, prepared %s, in %.0fs.",
                    self.directory, kept["prepared"], time.monotonic() - started)
        return caches

    def partial(self) -> Path:
        """An empty directory beside the entry for a preparation to fill."""
        partial = self.directory.with_name(self.directory.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        return partial

    def keep(self, partial: Path) -> None:
        """``partial``'s caches kept as this entry; every entry kept under
        another :data:`PREPARATION_VERSION` deleted, as no start reads it."""
        (partial / "key.json").write_text(json.dumps({
            "key": self.key,
            "prepared": time.strftime("%Y-%m-%d %H:%M"),
        }, indent=1, sort_keys=True), encoding="utf-8")
        shutil.rmtree(self.directory, ignore_errors=True)
        partial.rename(self.directory)
        logger.info("Control score: kept in %s for later starts.", self.directory)
        for other in self.directory.parent.glob("control-score-*/key.json"):
            if json.loads(other.read_text(encoding="utf-8"))["key"].get(
                    "preparation_version") != PREPARATION_VERSION:
                logger.info("Control score: %s, of an earlier preparation version, deleted.",
                            other.parent)
                shutil.rmtree(other.parent, ignore_errors=True)


@dataclass(frozen=True)
class _Job:
    """One worker's stratum, and the file its cache is written to."""

    recipe: StepScoringRecipe
    selection: SelectionSet
    stratum: str
    read: StratumReader
    union: tuple[FieldSpec, ...]
    mask: str
    scope: HalfScope
    result: Path


@dataclass(frozen=True)
class _Prepared:
    """A worker's stratum written to its job's file, and the texts it truncated."""

    stratum: str
    truncated: tuple[tuple[str, tuple], ...]


@dataclass(frozen=True)
class _Failed:
    """A worker's exception: itself where it survives pickling, and its traceback."""

    stratum: str
    traceback: str
    error: BaseException | None

    def exception(self) -> BaseException:
        header = f"control-score worker for {self.stratum} failed:\n{self.traceback}"
        if self.error is None:
            return RuntimeError(header)
        self.error.add_note(header)
        return self.error


def _next_message(messages, processes: dict, caches: dict):
    """The next message; raises when a worker died with its stratum unsent."""
    while True:
        try:
            return messages.get(timeout=POLL_SECONDS)
        except queue.Empty:
            pass
        dead = next(((stratum, process) for stratum, process in processes.items()
                     if stratum not in caches and not process.is_alive()), None)
        if dead is not None:
            return _last_message(messages, *dead)


def _last_message(messages, stratum: str, process):
    """A dead worker's last message; raises when it died with its stratum
    unsent."""
    try:
        return messages.get(timeout=LAST_MESSAGE_SECONDS)
    except queue.Empty:
        raise RuntimeError(
            f"control-score worker for {stratum} died (exit code "
            f"{process.exitcode}) without its stratum") from None


def _prepare(job: _Job, messages) -> None:
    """A worker's whole life: its stratum prepared, written, and announced."""
    from effects.application.step_preparation import StepPreparer

    exit_with_parent()
    root = logging.getLogger()
    root.handlers[:] = [QueueHandler(messages)]
    root.setLevel(logging.INFO)
    try:
        preparer = StepPreparer(job.recipe.settings)
        plan = StratumPlan(job.recipe.source(preparer), job.union, job.mask, job.scope)
        cache = prepare_stratum(job.selection, job.stratum, job.read, plan)
        with job.result.open("wb") as file:
            pickle.dump(cache, file, protocol=pickle.HIGHEST_PROTOCOL)
        messages.put(_Prepared(job.stratum, tuple(preparer.truncated)))
    except BaseException as error:  # noqa: BLE001 — every failure goes back to the run
        messages.put(_Failed(job.stratum, traceback.format_exc(), portable(error)))
