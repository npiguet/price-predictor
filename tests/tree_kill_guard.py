"""No made-up PID reaches the operating system's process-tree kill.

``forge_runner.jvm``'s ``kill_process_tree`` runs ``taskkill /F /T /PID <pid>`` on
Windows (``os.killpg`` elsewhere) through ``_processes._kill_tree``, which it
looks up at each call. A test's fake process has a made-up PID, which may be the
PID of a real process on the machine. :func:`install` replaces ``_kill_tree``,
so the real tree kill is out of reach however a caller came to hold
``kill_process_tree``: a module's attribute, a class's, a default argument, a
dict's entry, a ``functools.partial`` or a test module's own name.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

from forge_runner import jvm
from forge_runner.jvm import _processes
from price_predictor.infrastructure import forge_worker_pool

#: The real tree kill, taken before :func:`install` replaces it.
REAL_KILL_TREE = _processes._kill_tree

#: The modules of ours that bind ``kill_process_tree`` as they load, the package
#: that shows it included. Loading
#: them here, with the real kill still in place, lets a test that puts it back
#: at the names that held it (``real_process_kill``) reach theirs too.
BOUND_AT_LOAD = (jvm, forge_worker_pool)

#: The real class, whatever a test puts at ``subprocess.Popen``.
_POPEN = subprocess.Popen


class _TreeKillGuard:
    """What stands at ``_processes._kill_tree``."""

    def __init__(self) -> None:
        self.real_children_allowed = False

    def __call__(self, proc) -> None:
        """End ``proc`` alone, by its own ``kill()``. Where the real tree kill is
        allowed it runs, but for a real child only: a thread that outlived an
        earlier test can still hand over its fake then. The class is compared
        exactly, as a ``MagicMock(spec=Popen)`` passes ``isinstance``."""
        if self.real_children_allowed and type(proc) is _POPEN:
            REAL_KILL_TREE(proc)
        else:
            proc.kill()


_GUARD = _TreeKillGuard()


def install() -> None:
    """Put the guard in place for the rest of the process. It is never taken
    out: a daemon thread can outlive the last test and still kill."""
    _processes._kill_tree = _GUARD


@contextmanager
def real_children_tree_killed() -> Iterator[None]:
    """Let the real tree kill end real children, and only those, meanwhile."""
    before = _GUARD.real_children_allowed
    _GUARD.real_children_allowed = True
    try:
        yield
    finally:
        _GUARD.real_children_allowed = before
