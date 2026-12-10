"""A training run's control score prepared one stratum per spawned process.

The control score's cache is two strata's halves, each read and prepared once
at startup (``control_stratum.prepare_stratum``) on one core: in process, the
second waits on the first. Each worker here rebuilds the run's scoring source
from the preparer's settings (:class:`StepScoringRecipe`), so it prepares what
the training process would; it hands its stratum's cache back through a file
(a cache is gigabytes of tensors, which a pipe would copy and, under torch's
reductions, map one at a time), and its log lines and truncated texts back
through a queue, so both reach the run's log as they would in process.
"""

from __future__ import annotations

import logging
import multiprocessing
import pickle
import queue
import tempfile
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

    def prepare(self, selection: SelectionSet, readers: Mapping[str, StratumReader],
                plan: StratumPlan) -> dict[str, StratumCache]:
        """Every stratum of ``readers`` prepared under ``plan``, as
        :func:`prepare_stratum` prepares it in process. A worker's exception
        is raised here, itself where it survives pickling."""
        context = multiprocessing.get_context("spawn")
        messages = context.Queue()
        with tempfile.TemporaryDirectory(prefix="control-score-") as scratch:
            processes = {}
            try:
                for stratum in sorted(readers):
                    job = _Job(self.recipe, selection, stratum, readers[stratum], plan.union,
                               plan.mask, plan.scope, Path(scratch) / f"{stratum}.pickle")
                    process = context.Process(
                        target=_prepare, args=(job, messages),
                        name=f"control-score-{stratum}", daemon=True)
                    process.start()
                    processes[stratum] = process
                logger.info("Control score: %d strata prepared side by side, a process each.",
                            len(processes))
                return self._collect(messages, processes, Path(scratch))
            finally:
                for process in processes.values():
                    if process.is_alive():
                        process.terminate()
                    process.join()

    def _collect(self, messages, processes: dict, scratch: Path) -> dict[str, StratumCache]:
        caches: dict[str, StratumCache] = {}
        while len(caches) < len(processes):
            message = _next_message(messages, processes, caches)
            if isinstance(message, logging.LogRecord):
                logging.getLogger(message.name).handle(message)
            elif isinstance(message, _Failed):
                raise message.exception()
            else:
                for text, keys in message.truncated:
                    self.truncations.note(text, keys)
                with (scratch / f"{message.stratum}.pickle").open("rb") as file:
                    caches[message.stratum] = pickle.load(file)
        return caches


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
        for stratum, process in processes.items():
            if stratum not in caches and not process.is_alive():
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
