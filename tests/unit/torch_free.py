"""Which modules load torch, found out in one fresh interpreter for them all."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence

from tests.unit.effects.file_builders import fresh_interpreter_env

#: Imports the modules named on stdin in turn, up to the first that loads torch
#: or fails, and prints the verdict on each it got to.
_PROBE = """
import importlib, json, sys, traceback
verdicts = {}
for name in json.load(sys.stdin):
    try:
        importlib.import_module(name)
        verdicts[name] = "loads torch" if "torch" in sys.modules else ""
    except BaseException:
        verdicts[name] = traceback.format_exc()
    if verdicts[name]:
        break
print(json.dumps(verdicts))
"""


def torch_verdicts(modules: Sequence[str]) -> dict[str, str]:
    """For each of ``modules``: empty when it loads no torch, else that it does
    or the error its import raised.

    A module imported while torch is still absent loads none, whatever an
    earlier one had already imported for it. Past the first that fails nothing
    can be said of the rest in that interpreter: they get another. What this
    does not show is that a module imports on its own, as an earlier one can
    hide a circular import."""
    verdicts: dict[str, str] = {}
    while len(verdicts) < len(modules):
        left = [name for name in modules if name not in verdicts]
        child = subprocess.run(
            [sys.executable, "-c", _PROBE], input=json.dumps(left),
            capture_output=True, text=True, check=True, env=fresh_interpreter_env(),
        )
        verdicts |= json.loads(child.stdout.splitlines()[-1])
    return verdicts
