"""Every script under ``scripts/`` with a ``__main__`` entry point prints its usage on
``--help`` and exits 0: its imports resolve from the script's own directory, as when
it is run by path.

Scripts that parse no arguments are listed in ``NO_HELP`` and not run: ``--help``
would run them for real (``effect_gen2_report/build_data.py`` would overwrite the
gen-2 record's committed CSVs)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"

NO_HELP = {
    "effect_gen2_report/build_data.py": "no parser: rewrites the gen-2 record's CSVs",
    "effect_gen2_report/make_diagrams.py": "no parser: draws every diagram",
    "effect_gen2_report/make_charts.py": "takes chart names, not flags",
}


def _entry_points() -> list[str]:
    return sorted(
        path.relative_to(SCRIPTS).as_posix()
        for path in SCRIPTS.rglob("*.py")
        if "__pycache__" not in path.parts
        and 'if __name__ == "__main__":' in path.read_text(encoding="utf-8")
    )


ENTRY_POINTS = _entry_points()


def test_every_skipped_script_still_exists():
    assert set(NO_HELP) <= set(ENTRY_POINTS)


@pytest.mark.parametrize("script", [s for s in ENTRY_POINTS if s not in NO_HELP])
def test_help_prints_usage(script):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), "--help"],
        capture_output=True, text=True, cwd=REPO, timeout=300,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": "-1"},
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "usage:" in result.stdout
