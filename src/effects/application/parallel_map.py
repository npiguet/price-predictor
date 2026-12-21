"""One task over many shards, in a process pool or in process, with progress."""

from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

#: The context this pool worker process built, once, at its start.
_CONTEXT: Any = None


def _install_context(factory: Callable[[], Any]) -> None:
    global _CONTEXT
    _CONTEXT = factory()


def _call_in_context(task: Callable[[Any, Any], Any], item: Any) -> Any:
    return task(_CONTEXT, item)


def progress_line(*, done: int, total: int, elapsed: float) -> str:
    """``done of total`` with the rate and the time left."""
    rate = done / elapsed if elapsed > 0 else 0.0
    left = (total - done) / rate if rate > 0 else 0.0
    if rate <= 0:
        return f"{done} of {total} shard(s)"
    return (
        f"{done} of {total} shard(s), {rate * 60:.0f}/min, "
        f"~{left / 60:.0f} min left"
    )


@dataclass(frozen=True)
class ParallelPass:
    """How :func:`run_parallel` runs its task: in ``workers`` processes (None:
    the usable cores), a progress line naming ``label`` every
    ``progress_every`` items (0: none), and, with ``context``, an object each
    process builds once and the task takes first."""

    workers: int | None
    label: str
    progress_every: int
    context: Callable[[], Any] | None = None

    def pool_size(self, total: int) -> int:
        """The processes a pass over ``total`` items starts, capped at the
        item count; one or fewer runs in this process."""
        workers = self.workers
        if workers is None:
            workers = os.process_cpu_count() or 1
        return min(workers, total)


class _Progress:
    """A pass's progress line, logged every ``progress_every`` items and at
    the end, never on a pass no longer than one interval."""

    def __init__(self, how: ParallelPass, total: int) -> None:
        self.label = how.label
        self.every = how.progress_every
        self.total = total
        self.started = time.monotonic()

    def report(self, done: int) -> None:
        if not self.every or self.total <= self.every:
            return
        if done % self.every == 0 or done == self.total:
            logger.info("%s %s", self.label, progress_line(
                done=done, total=self.total, elapsed=time.monotonic() - self.started,
            ))


def run_parallel[T, R](
    items: Sequence[T], task: Callable[..., R], how: ParallelPass,
) -> Iterator[R]:
    """``task`` over every item, results in input order, logging progress.

    With ``how.context``, each process calls it once and every item is run as
    ``task(built, item)``, so what a task reads per process, such as a sidecar
    cache, is built once per process rather than once per item; without it,
    ``task(item)``. ``how.workers`` defaults to the usable cores, capped at
    the item count; one or fewer runs everything in this process, otherwise
    ``task`` and ``context`` must pickle. Progress is logged every
    ``how.progress_every`` items and at the end, never on a pass no longer
    than one interval.
    """
    progress = _Progress(how, len(items))
    if how.pool_size(len(items)) <= 1:
        yield from _in_process(items, task, how.context, progress)
    else:
        yield from _in_pool(items, task, how, progress)


def _in_process[T, R](
    items: Sequence[T], task: Callable[..., R], context: Callable[[], Any] | None,
    progress: _Progress,
) -> Iterator[R]:
    run = task if context is None else functools.partial(task, context())
    for done, item in enumerate(items, start=1):
        yield run(item)
        progress.report(done)


def _in_pool[T, R](
    items: Sequence[T], task: Callable[..., R], how: ParallelPass, progress: _Progress,
) -> Iterator[R]:
    context = how.context
    with ProcessPoolExecutor(
        max_workers=how.pool_size(len(items)),
        initializer=None if context is None else _install_context,
        initargs=() if context is None else (context,),
    ) as pool:
        run = task if context is None else functools.partial(_call_in_context, task)
        for done, result in enumerate(pool.map(run, items, chunksize=1), start=1):
            yield result
            progress.report(done)
