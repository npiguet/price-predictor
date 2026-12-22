"""The run manifests a test writes: their commits fixed, their fields checked."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from run_files.run_manifest import _manifest

COMMITS = {"repo": "abc1234", "forge": "d44cf28", "dirty": False}


def fix_commits(
    monkeypatch: pytest.MonkeyPatch, forge: str | None = "d44cf28", dirty: bool = False,
) -> None:
    """Every ``run.json`` records ``abc1234`` for this repository, ``forge`` for Forge."""
    commits = COMMITS | {"forge": forge, "dirty": dirty}
    monkeypatch.setattr(_manifest, "read_commits", lambda *_args, **_kw: dict(commits))


def run_as_command(
    run_dir: Path, body: Callable[[], int | None], command: str,
) -> int | None:
    """Run ``body`` as a CLI runs a handler: inside ``run_dir``'s ``run.json``,
    recorded as ``command``."""
    return _manifest.run_recorded(run_dir, body, _manifest.RunCommand(command))


def assert_well_formed(run_dir: Path, *, command: str, status: str = "finished") -> dict:
    """``run_dir``'s manifest, checked field by field against the skill's shape."""
    document = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert document["run"] == run_dir.resolve().as_posix()
    assert document["purpose"] is None
    assert document["status"] == status
    assert document["superseded_by"] is None
    assert document["commands"] == [command]
    assert document["commits"] == COMMITS
    assert document["continues"] == []
    assert document["started"] and document["ended"]
    assert document["outcome"].startswith("exit ")
    return document
