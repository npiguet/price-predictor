"""The gen-3 report's anthem rows, read from the probe's console."""

from __future__ import annotations

from effect_gen3_report.build_run_data import anthem

_CONSOLE = "\n".join((
    '.venv/Scripts/python.exe -u scripts/effect_knowledge_probes/anthem.py old.pt',
    'the anthem destroyed: 9 records, 9 creatures it reached, 9 of which '
    'the rule kills, 9 creatures it did not reach',
    '| relations | AUC against the rule | destroyed, rule kills |',
    '|---|---:|---:|',
    '| as trained | 0.100 | 0.100 |',
    '.venv/Scripts/python.exe -u scripts/effect_knowledge_probes/anthem.py new.pt',
    'epochs (96), 2 validation boards with an anthem keeping a damaged '
    'creature alive, 3 where an anthem leaves',
    'the anthem destroyed: 2 records, 3 creatures it reached, 1 of which '
    'the rule kills, 5 creatures it did not reach',
    '| relations | AUC against the rule | destroyed, rule kills |',
    '|---|---:|---:|',
    '| as trained | 0.556 | nan |',
    '| no relations | 0.618 | 0.012 |',
    'the anthem leaves in the record: 3 records, 4 creatures it reached (2 '
    'creatures in all lose toughness), 6 it did not; recorded mean '
    'toughness change: reached -1.099, unreached -0.006',
    '| relations | AUC, toughness fell |',
    '|---|---:|',
    '| as trained | 0.849 |',
)) + "\n"


def test_the_last_run_is_read_with_its_counts(tmp_path):
    (tmp_path / "anthem").mkdir()
    (tmp_path / "anthem" / "console.log").write_text(_CONSOLE, encoding="utf-8")
    rows = {(r["scenario"], r["relations"], r["measure"]): r["value"] for r in anthem(tmp_path)}
    assert rows == {
        ("destroyed", "all", "records"): 2,
        ("destroyed", "all", "reached"): 3,
        ("destroyed", "all", "rule kills"): 1,
        ("destroyed", "all", "unreached"): 5,
        ("destroyed", "as trained", "AUC against the rule"): 0.556,
        ("destroyed", "no relations", "AUC against the rule"): 0.618,
        ("destroyed", "no relations", "destroyed, rule kills"): 0.012,
        ("leaves", "all", "records"): 3,
        ("leaves", "all", "reached"): 4,
        ("leaves", "all", "toughness fell"): 2,
        ("leaves", "all", "unreached"): 6,
        ("leaves", "as trained", "AUC, toughness fell"): 0.849,
    }
