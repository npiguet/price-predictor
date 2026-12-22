"""Only ``jvm_processes`` kills a process by its PID.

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

_SRC = Path(__file__).parents[2] / "src"

#: The one module that may.
_THE_KILLER = _SRC / "price_predictor" / "infrastructure" / "jvm_processes.py"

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


def test_only_jvm_processes_kills_by_pid():
    found = [
        f"{path.relative_to(_SRC).as_posix()}:{line}"
        for path in sorted(_SRC.rglob("*.py")) if path != _THE_KILLER
        for line in _direct_kills(path.read_text(encoding="utf-8"))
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
