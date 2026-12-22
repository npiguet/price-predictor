"""Fixtures every unit test gets."""

from __future__ import annotations

import os
import sys
import threading
import weakref
from collections.abc import Iterator
from types import ModuleType

import pytest

from forge_runner import jvm
from forge_runner.jvm import _processes
from sealed.infrastructure.forge_workers import WorkerLaunch
from tests import tree_kill_guard
from tests.unit.worker_starts import WorkerStarts

# At import, so before any test module is collected: the names KillGuard
# replaces are not the only places that can hold the kill. The guard's module
# also loads the modules of ours that bind the kill as they load, so KillGuard
# finds them; a module loaded later binds the stand-in.
tree_kill_guard.install()

#: The packages whose modules can hold a name for the process-tree kill.
OWN_PACKAGES = (
    "run_files", "cards", "forge_runner", "price_predictor", "sealed", "draft", "effects",
)

#: The real ``kill_process_tree``, taken before anything replaces it.
_REAL_KILL = _processes.kill_process_tree


#: Threads each pytest-xdist worker gives torch and the BLAS/OpenMP pools, so
#: six workers share the cores instead of each starting one thread per core.
XDIST_WORKER_THREADS = 2


def _limit_worker_threads() -> None:
    """Cap the thread pools of one xdist worker (a plain run is left alone)."""
    if "PYTEST_XDIST_WORKER" not in os.environ:
        return
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(XDIST_WORKER_THREADS)
    threadpool_limits(XDIST_WORKER_THREADS)


def pytest_configure(config):
    _limit_worker_threads()
    config.addinivalue_line(
        "markers",
        "real_process_kill: let this test reach the real process-tree kill "
        "(taskkill /F /T); only for a test that kills a real child of its own",
    )


class KillGuard:
    """Holds the stand-in for the process-tree kill at every name that held the
    real one, from the first test's setup on, and records what it is handed.

    What keeps a made-up PID from the operating system is not this but
    ``tests/tree_kill_guard.py``, which covers the holders no name leads to.
    The patch is never undone, because a worker pool's daemon monitor threads
    can outlive the test that started them (``ForgeWorkerPool.run`` joins them
    with a timeout) and still look the kill up afterwards.

    The stand-in records the process and calls its own ``kill()``, which ends
    a fake (and, for a real child, only that child). It records into the list
    of the test that started the calling thread: ``begin_test`` hands every
    thread still alive at a test's setup to the record of the test before, so
    a late kill from an outlived thread never lands in the current test's
    record. Kills from threads alive before the first test go to ``stray``.
    """

    def __init__(self) -> None:
        self.stray: list = []
        #: The current test's record.
        self.killed: list = self.stray
        #: Every (module, attribute) the guard replaced.
        self.sites: list[tuple[ModuleType, str]] = []
        self._record_of: weakref.WeakKeyDictionary[threading.Thread, list] = (
            weakref.WeakKeyDictionary()
        )

    def stand_in(self, proc, **_options) -> bool:
        self._record_of.get(threading.current_thread(), self.killed).append(proc)
        proc.kill()
        return True

    def begin_test(self) -> list:
        """Start a new record; threads alive now belong to earlier tests."""
        main = threading.main_thread()
        for thread in threading.enumerate():
            if thread is not main and thread not in self._record_of:
                self._record_of[thread] = self.killed
        self.killed = []
        return self.killed

    def patch_new_sites(self) -> None:
        """Replace the real kill wherever a loaded module of ours still holds it:
        a module loaded before the session patch, or during a marked test."""
        for name, module in list(sys.modules.items()):
            if module is None or name.split(".")[0] not in OWN_PACKAGES:
                continue
            self._patch_module(module)

    def _patch_module(self, module: ModuleType) -> None:
        for attr, value in list(vars(module).items()):
            if value is _REAL_KILL:
                setattr(module, attr, self.stand_in)
                self.sites.append((module, attr))


@pytest.fixture(scope="session", autouse=True)
def _kill_guard() -> KillGuard:
    guard = KillGuard()
    guard.patch_new_sites()
    return guard


@pytest.fixture(autouse=True)
def killed_process_trees(request, _kill_guard: KillGuard) -> Iterator[list]:
    """The processes this test handed the process-tree kill, in order.

    A test patching the kill itself still works: its patch sits on top of the
    stand-in. ``@pytest.mark.real_process_kill`` puts the real kill back at
    every name for that test alone, where it reaches real children only.
    """
    _kill_guard.patch_new_sites()
    killed = _kill_guard.begin_test()
    if request.node.get_closest_marker("real_process_kill") is None:
        yield killed
        return
    with tree_kill_guard.real_children_tree_killed(), pytest.MonkeyPatch.context() as real:
        for module, attr in _kill_guard.sites:
            real.setattr(module, attr, _REAL_KILL)
        yield killed


@pytest.fixture(autouse=True)
def _no_stale_staging_check(monkeypatch):
    """Never empty the machine's real Forge custom-cards directory.

    The first JVM command a process builds clears the altered-card scripts a
    killed ``collect-altered-cards`` left staged there; a unit test building a
    command would otherwise reach the real ``../forge``."""
    monkeypatch.setattr(_processes, "clear_stale_staging", lambda: None)
    # A collect-altered-cards claims the real directory before its sidecar pass.
    monkeypatch.setattr(jvm, "claim_staging", lambda directory=None: None)


@pytest.fixture(autouse=True)
def _no_java_version_probe(monkeypatch):
    """Answer the JVM-version question without spawning ``java -version``.

    ``build_jvm_command`` asks it once per process to decide on JDK 24+'s
    Unsafe memory-access option. Unanswered here, the first unit test to build
    a command would spawn a JVM, and a test that patches ``subprocess.run``
    would see the probe as one of its own calls depending on test order. An
    unidentified JVM gets the command a pre-24 JDK gets, which is what every
    command-shape assertion was written against.
    """
    monkeypatch.setattr(_processes, "java_feature_version", lambda: None)


@pytest.fixture
def stub_classpath(monkeypatch) -> str:
    """A command's Forge classpath, for a test on a machine without the connector JAR."""
    monkeypatch.setattr(_processes, "build_forge_classpath", lambda **_kw: "fake-classpath")
    return "fake-classpath"


@pytest.fixture
def worker_starts(monkeypatch) -> WorkerStarts:
    """Replace ``WorkerLaunch.start`` for the test: no JVM is spawned, every
    start answers with a fake process that has exited cleanly, and the
    launches started are kept."""
    from tests.unit.fake_process import FakeProcess

    starts = WorkerStarts(lambda _launch, _log_file: FakeProcess(pid=1000, returncode=0))
    monkeypatch.setattr(
        WorkerLaunch, "start",
        lambda launch, *, log_file=None: starts.start(launch, log_file),
    )
    return starts
