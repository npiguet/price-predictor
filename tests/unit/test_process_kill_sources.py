"""Only ``forge_runner.jvm`` kills a process by its PID, and the modules that bind
its kill as they load are known.

``tests/tree_kill_guard.py`` keeps a made-up PID from the operating system by
replacing the one function that hands it over. A second direct kill anywhere in
``src/`` would pass it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.tree_kill_guard import BOUND_AT_LOAD
from tests.unit.boundary_checks import ROOT, python_files, sources

_SRC = ROOT / "src"

#: The one module that may.
_THE_KILLER = _SRC / "forge_runner" / "jvm" / "_processes.py"

#: Kill by PID (or by a handle opened from one) whatever they are reached through.
_KILLING_NAMES = {"killpg", "TerminateProcess", "psutil"}
#: Programs and functions a string can name.
_KILLING_TEXTS = ("taskkill", "TerminateProcess", "killpg")
#: ``os`` functions that kill; ``kill`` alone is also a ``Popen``'s method.
_OS_KILLS = {"kill", "killpg", "*"}

#: What a source holds when any of the above can be in it, or ``os`` under
#: another name: the others are not parsed, which takes seconds for all of them.
_WORTH_PARSING = re.compile(r"kill|TerminateProcess|psutil|import \*|\bos as\b")


def _docstrings(tree: ast.AST) -> set[int]:
    """The ids of the bare strings: documentation, not code."""
    return {
        id(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def _import_kills(node: ast.Import) -> bool:
    return any(
        alias.name.split(".")[0] == "psutil" or (alias.name == "os" and alias.asname)
        for alias in node.names
    )


def _import_from_kills(node: ast.ImportFrom) -> bool:
    if node.module == "os":
        return any(alias.name in _OS_KILLS for alias in node.names)
    return (node.module or "").split(".")[0] == "psutil"


def _attribute_kills(node: ast.Attribute) -> bool:
    of_os = isinstance(node.value, ast.Name) and node.value.id == "os"
    return node.attr in _KILLING_NAMES or (of_os and node.attr == "kill")


def _kills(node: ast.AST) -> bool:
    match node:
        case ast.Import():
            return _import_kills(node)
        case ast.ImportFrom():
            return _import_from_kills(node)
        case ast.Attribute():
            return _attribute_kills(node)
        case ast.Name(id=name):
            return name in _KILLING_NAMES
        case ast.Constant(value=str(text)):
            return any(killing in text for killing in _KILLING_TEXTS)
    return False


def _direct_kills(source: str) -> Iterator[int]:
    """The lines of ``source`` that kill by PID, or could under another name."""
    if not _WORTH_PARSING.search(source):
        return
    tree = ast.parse(source)
    documentation = _docstrings(tree)
    for node in ast.walk(tree):
        if id(node) not in documentation and _kills(node):
            yield node.lineno


def _sources_beside_the_killer() -> Iterator[tuple[Path, str]]:
    """Every source file but the one that may kill, with its text."""
    files = [path for path in python_files(_SRC) if path != _THE_KILLER]
    return zip(files, sources(files))


def test_only_forge_runner_jvm_kills_by_pid():
    found = [
        f"{path.relative_to(_SRC).as_posix()}:{line}"
        for path, source in _sources_beside_the_killer()
        for line in _direct_kills(source)
    ]
    assert found == []


@pytest.mark.parametrize("source", [
    "import os\nos.kill(pid, 9)",
    "import os\nos.killpg(pid, 9)",
    "import os as system\nsystem.kill(pid, 9)",
    "from os import kill",
    "from os import killpg as end",
    "from os import *",
    "import psutil",
    "from psutil import Process",
    "kernel32.TerminateProcess(handle, 1)",
    "subprocess.run(['taskkill', '/PID', pid])",
    "subprocess.run(f'taskkill /PID {pid}')",
    "getattr(os, 'killpg')(pid, 9)",
])
def test_a_direct_kill_is_found(source):
    assert list(_direct_kills(source))


def test_a_docstring_and_a_process_own_kill_are_not_kills():
    source = '"""Unlike taskkill."""\ndef end(proc):\n    """No os.killpg."""\n    proc.kill()'
    assert list(_direct_kills(source)) == []


_KILL = "kill_process_tree"


def _run_at_load(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and what is evaluated under it as its module loads: all but the
    bodies of functions, whose default arguments and decorators are."""
    yield node
    is_function = isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    for child in ast.iter_child_nodes(node):
        if not (is_function and child in node.body):
            yield from _run_at_load(child)


def _import_names_the_kill(node: ast.ImportFrom) -> bool:
    names = {alias.name for alias in node.names}
    star = "*" in names and node.module in ("forge_runner.jvm", "forge_runner.jvm._processes")
    return star or _KILL in names


def _names_the_kill(node: ast.AST) -> bool:
    match node:
        case ast.ImportFrom():
            return _import_names_the_kill(node)
        case ast.Name(id=name) | ast.Attribute(attr=name) | ast.Constant(value=name):
            return name == _KILL
    return False


def _binds_the_kill_at_load(source: str) -> bool:
    if "forge_runner" not in source:
        return False
    return any(_names_the_kill(node) for node in _run_at_load(ast.parse(source)))


def test_the_modules_that_bind_the_kill_at_load_are_known():
    found = {
        path for path, source in _sources_beside_the_killer() if _binds_the_kill_at_load(source)
    }
    assert found == {Path(module.__file__) for module in BOUND_AT_LOAD}


@pytest.mark.parametrize("source", [
    "from forge_runner.jvm import kill_process_tree as end",
    "from forge_runner.jvm import *",
    "from forge_runner.jvm._processes import *",
    "from forge_runner import jvm\nend = jvm.kill_process_tree",
    "from forge_runner import jvm\nclass A:\n    end = jvm.kill_process_tree",
    "from forge_runner import jvm\ndef f(end=jvm.kill_process_tree): pass",
    "from forge_runner import jvm\nend = getattr(jvm, 'kill_process_tree')",
])
def test_a_load_time_binding_is_found(source):
    assert _binds_the_kill_at_load(source)


@pytest.mark.parametrize("source", [
    "def f():\n    from forge_runner.jvm import kill_process_tree\n    kill_process_tree(1)",
    "from forge_runner import jvm\ndef f():\n    jvm.kill_process_tree(1)",
])
def test_a_lookup_inside_a_function_binds_nothing_at_load(source):
    assert not _binds_the_kill_at_load(source)
