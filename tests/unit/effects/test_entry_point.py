"""``python -m effects``'s thread-pool settings: in the environment before
torch or NumPy is first imported, since each reads its own once, at load."""

from __future__ import annotations

import json
import os
import subprocess
import sys

#: Imports ``effects.__main__`` in a fresh interpreter, then torch (which a
#: command may load only when it runs), and reports the environment at the
#: moment torch and NumPy were first imported.
PROBE = r"""
import importlib.abc, json, os, sys
seen = {}
class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in ("torch", "numpy") and name not in seen:
            seen[name] = {k: os.environ.get(k) for k in ("KMP_BLOCKTIME", "OPENBLAS_NUM_THREADS")}
        return None
sys.meta_path.insert(0, Watch())
import effects.__main__
import torch
print(json.dumps(seen))
"""


def _imported_under(env: dict[str, str]) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("KMP_BLOCKTIME", "OPENBLAS_NUM_THREADS")}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return env


def test_the_thread_settings_are_in_place_before_torch_and_numpy_load():
    seen = _imported_under(_clean_env())
    assert set(seen) == {"torch", "numpy"}
    for settings in seen.values():
        assert settings == {"KMP_BLOCKTIME": "0", "OPENBLAS_NUM_THREADS": "1"}


def test_a_value_already_in_the_environment_wins():
    env = _clean_env() | {"KMP_BLOCKTIME": "200"}
    seen = _imported_under(env)
    assert all(settings["KMP_BLOCKTIME"] == "200" for settings in seen.values())
