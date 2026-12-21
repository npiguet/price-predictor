"""Worker processes that prepare training steps: the host half, off the GIL.

Shard ``k`` goes to worker ``k mod N``, each with a queue of its own, which
keeps the run order fixed with no sequencing protocol. Pinning happens in the
training process, because page-locked memory does not survive the trip
between processes.

Application-level process orchestration: which part of a training step runs
in which process, and what crosses between them. How tensors cross is
:mod:`effects.infrastructure.tensor_packing`'s.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import pickle
import queue
import threading
import traceback
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.multiprocessing as torch_mp

from effects.application.step_preparation import (
    PreparerSettings,
    ShardClosed,
    ShardTask,
    StepPreparer,
    StepReady,
)
from effects.infrastructure.shard_io import load_shard
from effects.infrastructure.tensor_packing import PackedStep, pack, unpack

logger = logging.getLogger(__name__)

#: How long a blocking queue call waits before checking the other end is alive.
POLL_SECONDS = 0.5

#: Prepared steps the receiver thread holds ready beyond the one training;
#: each is pinned memory, which this bounds.
READY_STEPS = 2


@dataclass(frozen=True)
class WorkerFailed:
    """What a worker sends in place of the rest of a shard when it raises.

    ``error`` is the exception itself where it survives pickling, so the
    training process raises what the in-process path would have raised and
    the CLI maps a worker's refusal to the same exit code; None where it does
    not, or where the worker died without raising.
    """

    worker: int
    traceback: str
    error: BaseException | None = None

    def exception(self) -> BaseException:
        """What the training process raises: ``error`` with the worker's
        traceback attached as a note, else a ``RuntimeError`` carrying it."""
        header = f"step-preparation worker {self.worker} failed:\n{self.traceback}"
        if self.error is None:
            return RuntimeError(header)
        self.error.add_note(header)
        return self.error


def portable(error: BaseException) -> BaseException | None:
    """``error`` if a pickle round trip rebuilds it, else None: an exception
    with a constructor of its own may not unpickle on the far side."""
    try:
        pickle.loads(pickle.dumps(error))
    except Exception:  # noqa: BLE001 — any failure means "send the text only"
        return None
    return error


def exit_with_parent() -> None:
    """Exit this worker process when the training process does, even when it is
    killed outright and runs none of its shutdown."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


def work(index: int, settings: PreparerSettings, tasks, results) -> None:
    """A worker's whole life: prepare each task's shard until told to stop.

    An exception is sent back in place of the rest of its shard. The worker
    then never exits on its own: on Windows the shared memory of steps it
    queued ahead would die with it, before the traceback is read.
    """
    exit_with_parent()
    # Single-threaded Python; torch's own pool would only oversubscribe cores.
    torch.set_num_threads(1)
    try:
        preparer = StepPreparer(settings)
        while (task := tasks.get()) is not None:
            records = load_shard(task.shard)
            for message in preparer.steps(task, records):
                results.put(
                    pack(message) if isinstance(message, StepReady) else message,
                )
            # Before the next read, so one shard is all a worker holds.
            del records
    except KeyboardInterrupt:
        return
    except BaseException as error:
        results.put(WorkerFailed(index, traceback.format_exc(), portable(error)))
        while tasks.get() is not None:
            continue


class StepWorkerPool:
    """``workers`` step-preparing processes and the thread that reads them.

    ``shard`` yields the next submitted shard's messages (``ShardOpened``, its
    steps, ``ShardClosed``); ``depth`` is how many prepared steps each worker
    may hold queued.
    """

    def __init__(
        self, settings: PreparerSettings, *, workers: int, depth: int,
        pin: bool,
    ) -> None:
        context = torch_mp.get_context("spawn")
        self.workers = workers
        self.pin = pin
        self._tasks = [context.Queue() for _ in range(workers)]
        # Two beyond the steps: the shard's opening and closing messages.
        self._results = [context.Queue(maxsize=depth + 2) for _ in range(workers)]
        self._processes = [
            context.Process(
                target=work, args=(index, settings, self._tasks[index],
                                   self._results[index]),
                name=f"step-worker-{index}", daemon=True,
            )
            for index in range(workers)
        ]
        for process in self._processes:
            process.start()
        self._submitted = 0
        #: The worker each submitted shard went to, in run order.
        self._order: queue.Queue[int] = queue.Queue()
        self._ready: queue.Queue = queue.Queue(maxsize=READY_STEPS)
        self._stop = threading.Event()
        self._receiver = threading.Thread(
            target=self._receive, name="step-receiver", daemon=True,
        )
        self._receiver.start()

    def submit(self, task: ShardTask) -> None:
        worker = self._submitted % self.workers
        self._submitted += 1
        self._tasks[worker].put(task)
        self._order.put(worker)

    def shard(self) -> Iterator:
        """The next submitted shard's messages, in order, ending at its close;
        raises a worker's exception at the message it took the place of."""
        while True:
            item = self._take()
            if isinstance(item, BaseException):
                raise item
            yield item
            if isinstance(item, ShardClosed):
                return

    def _take(self):
        while True:
            try:
                return self._ready.get(timeout=POLL_SECONDS)
            except queue.Empty:
                if not self._receiver.is_alive():
                    return RuntimeError("the step receiver thread is gone")

    def _receive(self) -> None:
        """Read each shard back from its worker, unpack and pin each step."""
        try:
            while not self._stop.is_set():
                try:
                    worker = self._order.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                if not self._relay_shard(worker):
                    return
        except BaseException as exc:  # noqa: BLE001 — handed to the trainer
            self._hand_over(exc)

    def _relay_shard(self, worker: int) -> bool:
        """Hand over one shard's messages from ``worker``, up to its close or
        its failure; False once the pool is stopping."""
        while True:
            message = self._read(worker)
            if message is None:
                return False
            message = self._delivered(message)
            if not self._hand_over(message):
                return False
            if isinstance(message, (ShardClosed, BaseException)):
                return True

    def _delivered(self, message):
        """What the training process takes in place of ``message``: a step
        unpacked (and pinned), a worker's failure as its exception."""
        if isinstance(message, PackedStep):
            return unpack(message, pin=self.pin)
        if isinstance(message, WorkerFailed):
            return message.exception()
        return message

    def _read(self, worker: int):
        """The worker's next message, or None once the pool is stopping."""
        process = self._processes[worker]
        while not self._stop.is_set():
            try:
                return self._results[worker].get(timeout=POLL_SECONDS)
            except queue.Empty:
                if not process.is_alive():
                    return self._died(worker)
            except Exception:
                # A step whose shared memory went with a worker that died
                # holding it: the death is the error worth reporting.
                if process.is_alive():
                    raise
                return self._died(worker)
        return None

    def _died(self, worker: int) -> WorkerFailed:
        return WorkerFailed(
            worker,
            f"exited with code {self._processes[worker].exitcode} without "
            "reporting an error",
        )

    def _hand_over(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._ready.put(item, timeout=POLL_SECONDS)
                return True
            except queue.Full:
                continue
        return False

    def close(self) -> None:
        """Terminate every worker and stop the receiver; safe to call more
        than once. A worker holds nothing worth flushing."""
        self._stop.set()
        for process in self._processes:
            if process.is_alive():
                process.terminate()
        for process in self._processes:
            process.join(timeout=10)
        self._receiver.join(timeout=10)
        for channel in (*self._tasks, *self._results):
            # Nothing written to a queue whose reader is gone may hold up the
            # training process's own exit.
            channel.cancel_join_thread()
            channel.close()
