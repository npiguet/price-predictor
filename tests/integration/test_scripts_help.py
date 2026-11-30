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

# Their inputs are read at import or before any parsing, from pre-layout paths;
# they gain a parser when the sealed, draft and encoder probe families move into
# the artifact layout.
_PRE_LAYOUT_PROBES = {
    "draft_probes/make_figures.py",
    *(f"encoder_probes/{name}.py" for name in (
        "c1_keywords", "c1b_interactions", "c2_statlines", "c3_removal",
        "c4_body_vs_spell", "c5_types", "c6_spot", "c7_labelside", "c8_kw_vanilla",
        "c9_kw_pairs", "c10_cost_sweep", "c11_pip_ladder", "c12_on_curve",
        "c13_lifegain_split", "l_analyze", "make_figures", "p0b_card_table",
        "q1_blocks", "q2_attention", "q3_decode", "q4_token_geometry", "r1a_shuffle",
        "r1b_line_attribution", "r1c_scope_negation", "r1r2_derived",
        "r2a_memorization", "r2c_placebo_split", "s_r3", "s_r4", "s_r5", "s_r8",
        "s_r17", "s_r18")),
    *(f"scorer_probes/{name}.py" for name in (
        "human_rank_probe", "label_probe", "make_figures", "make_text_pca",
        "rarity_probe", "t0_landscape", "t5c_label_weights")),
}

NO_HELP = {
    **dict.fromkeys(_PRE_LAYOUT_PROBES, "reads pre-layout inputs before parsing"),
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
