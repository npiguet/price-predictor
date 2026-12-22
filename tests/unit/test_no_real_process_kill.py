"""No unit test reaches the real process-tree kill.

The real ``kill_process_tree`` runs ``taskkill /F /T /PID <pid>`` on Windows
(``os.killpg`` elsewhere). A fake process carries a made-up PID, so a unit test
that let it through would kill whatever process holds that PID on the machine.
``tests/tree_kill_guard.py`` replaces what the kill calls to do it, from before
the first test module is imported, so a caller holding the real function in any
way stops there. ``tests/unit/conftest.py`` swaps the kill for a recording
stand-in at every name of our modules that holds it; a test that means to kill a
real child opts out with ``@pytest.mark.real_process_kill``.

Every check here that calls the kill does so with ``subprocess.run`` and
``os.killpg`` recorded (``os_kills``), so a guard that fails kills nothing.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import subprocess
import sys
import threading
import types
from unittest.mock import MagicMock

import pytest

from forge_runner import jvm
from forge_runner.jvm import _processes
from forge_runner.jvm import kill_process_tree as real_kill
from tests import tree_kill_guard
from tests.unit.conftest import OWN_PACKAGES
from tests.unit.fake_process import FakeProcess

#: A module standing for one that bound the real kill at load, mid-session.
_PROBE = "effects._real_kill_probe"

#: What the kill called when this module was collected.
_TREE_KILL_AT_IMPORT = _processes._kill_tree

#: What a test leaves for the test after it: the pairs below need two setups.
_HANDOVER: dict = {}


class _ClassHolder:
    kill = staticmethod(real_kill)


def _default_argument_holder(proc, kill=real_kill):
    return kill(proc)


#: Ways to hold the real kill, bound as this module loads, that replacing the
#: attributes of our own modules does not reach.
_HOLDERS = {
    "a class attribute": _ClassHolder.kill,
    "a default argument": _default_argument_holder,
    "a dict entry": {"kill": real_kill}["kill"],
    "a partial": functools.partial(real_kill, timeout=0.01),
    "a test module's name": real_kill,
}


@pytest.fixture
def os_kills(monkeypatch) -> list:
    """What would have gone to the operating system; nothing does."""
    calls: list = []
    monkeypatch.setattr(_processes.subprocess, "run", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(os, "killpg", lambda *a: calls.append(a), raising=False)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid, raising=False)
    return calls


def _own_modules() -> list[types.ModuleType]:
    return [
        module for name, module in list(sys.modules.items())
        if module is not None and name.split(".")[0] in OWN_PACKAGES
    ]


def _holders_of_the_real_kill() -> list[str]:
    return [
        f"{module.__name__}.{attr}"
        for module in _own_modules()
        for attr, value in list(vars(module).items())
        if value is real_kill
    ]


@pytest.fixture(scope="module", autouse=True)
def _between_tests():
    """What the kill is outside any one test: before this file's first test
    sets up and after its last one tears down, when a pool's monitor thread
    that outlived its test would look it up."""
    state = {"real_before": _processes.kill_process_tree is real_kill}
    yield state
    sys.modules.pop(_PROBE, None)
    assert _processes.kill_process_tree is not real_kill, "the real kill is back between tests"
    assert _holders_of_the_real_kill() == []


def test_the_kill_is_replaced_before_any_test_sets_up(_between_tests):
    assert _between_tests["real_before"] is False


def test_every_module_that_binds_the_kill_as_it_loads_is_a_site(_kill_guard):
    """``test_process_kill_sources.py`` keeps ``BOUND_AT_LOAD`` complete."""
    patched = {module for module, _attr in _kill_guard.sites}
    assert {_processes, *tree_kill_guard.BOUND_AT_LOAD} <= patched


def test_a_module_first_loaded_now_binds_the_stand_in(tmp_path, os_kills, killed_process_trees):
    source = tmp_path / "late_binder.py"
    source.write_text(
        "from forge_runner.jvm import kill_process_tree\n"
        "class Holder:\n    kill = staticmethod(kill_process_tree)\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("late_binder", source)
    late = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(late)
    proc = FakeProcess(pid=1000, hang=True)

    late.Holder.kill(proc)

    assert late.kill_process_tree is not real_kill
    assert killed_process_trees == [proc]
    assert os_kills == []


def test_no_module_of_ours_holds_the_real_kill():
    assert _holders_of_the_real_kill() == []


def test_a_module_binding_the_real_kill_is_loaded_mid_session():
    """A module loaded before the patch, or during a marked test, keeps the real
    function under whatever name it imported it as."""
    probe = types.ModuleType(_PROBE)
    probe.kill_process_tree = real_kill
    probe.terminate_tree = real_kill
    sys.modules[_PROBE] = probe


def test_the_next_tests_setup_replaces_it():
    probe = sys.modules.pop(_PROBE, None)
    if probe is None:
        pytest.skip("runs after test_a_module_binding_the_real_kill_is_loaded_mid_session")
    assert probe.kill_process_tree is not real_kill
    assert probe.terminate_tree is not real_kill


@pytest.mark.parametrize("holder", _HOLDERS)
def test_the_real_kill_held_any_other_way_never_reaches_the_os(holder, os_kills):
    proc = FakeProcess(pid=1000, hang=True)

    assert _HOLDERS[holder](proc) is True

    assert os_kills == []
    assert proc.poll() is not None, "the guard still ends the fake process"


@pytest.mark.real_process_kill
@pytest.mark.parametrize("fake", [
    FakeProcess(pid=1000, hang=True),
    MagicMock(spec=subprocess.Popen, pid=1000, **{"poll.return_value": None}),
], ids=["a fake", "a mock passing isinstance"])
def test_a_fake_never_reaches_the_os_under_the_marker(fake, os_kills):
    """A thread that outlived an earlier test can kill its fake then."""
    _processes.kill_process_tree(fake)

    assert os_kills == []


def _real_child_class_instance() -> subprocess.Popen:
    """A ``Popen`` that started nothing and so holds no process."""
    child = subprocess.Popen.__new__(subprocess.Popen)
    child.pid = 1000
    child.returncode = None
    child._child_created = False
    child.kill = lambda: None
    return child


@pytest.mark.real_process_kill
def test_the_marker_lets_the_tree_kill_end_a_real_child(os_kills):
    _processes._kill_tree(_real_child_class_instance())

    assert len(os_kills) == 1


def test_without_the_marker_a_real_child_is_ended_alone(os_kills):
    _processes._kill_tree(_real_child_class_instance())

    assert os_kills == []


def test_the_guard_was_in_place_before_this_module_was_collected():
    assert _TREE_KILL_AT_IMPORT is not tree_kill_guard.REAL_KILL_TREE


def test_the_pool_kill_never_reaches_the_os(os_kills, killed_process_trees):
    proc = FakeProcess(pid=1000, hang=True)

    _processes.kill_process_tree(proc)

    assert os_kills == []
    assert killed_process_trees == [proc]
    assert proc.poll() is not None, "the stand-in still ends the fake process"


def test_the_kill_reached_through_the_package_never_reaches_the_os(os_kills, killed_process_trees):
    """How ``sealed`` and ``effects`` call it: ``jvm.kill_process_tree(proc)``."""
    proc = FakeProcess(pid=1000, hang=True)

    jvm.kill_process_tree(proc)

    assert os_kills == []
    assert killed_process_trees == [proc]


def test_the_kill_imported_inside_a_function_never_reaches_the_os(os_kills, killed_process_trees):
    proc = FakeProcess(pid=1000, hang=True)

    def stop() -> None:
        from forge_runner.jvm import kill_process_tree

        kill_process_tree(proc)

    stop()

    assert os_kills == []
    assert killed_process_trees == [proc]


def test_each_test_gets_its_own_record(killed_process_trees):
    assert killed_process_trees == []


def test_a_monitor_thread_outlives_its_test(killed_process_trees):
    """A pool joins its monitor threads with a timeout, so one can still kill
    after its test has ended and the next one has set up."""
    go = threading.Event()
    proc = FakeProcess(pid=1000, hang=True)

    def monitor() -> None:
        go.wait(timeout=30)
        _processes.kill_process_tree(proc)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    _HANDOVER.update(go=go, proc=proc, thread=thread, record=killed_process_trees)


def test_its_late_kill_stays_out_of_the_next_tests_record(killed_process_trees):
    if "thread" not in _HANDOVER:
        pytest.skip("runs after test_a_monitor_thread_outlives_its_test")
    _HANDOVER["go"].set()
    _HANDOVER["thread"].join(timeout=10)

    assert killed_process_trees == []
    assert _HANDOVER["record"] == [_HANDOVER["proc"]], "it lands in its own test's record"


@pytest.mark.real_process_kill
def test_the_marker_puts_the_real_kill_back_for_its_test(_kill_guard):
    assert _kill_guard.sites, "the session patched at least the defining module"
    for module, attr in _kill_guard.sites:
        assert getattr(module, attr) is real_kill, f"{module.__name__}.{attr}"
