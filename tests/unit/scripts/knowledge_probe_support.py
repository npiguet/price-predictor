"""Builders the knowledge-probe tests share: fixture lines, joins, selections, readings.

The grid boards (a cleared one-on-one block, an evasion pair) are
``tests/unit/effects/domain/grid_fixture_support``'s.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from effect_knowledge_probes import labels, sweeps

E_DIM = 8
_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = _ROOT / "tests" / "fixtures" / "effects"


def join_triggers(records):
    join = labels.TriggerJoin()
    for record in records:
        join.observe(record)
    return join.result()


def select_sweep_records(records, sidecars) -> dict:
    selector = sweeps.SweepSelector(sidecars)
    for record in records:
        selector.observe(record)
    return selector.result()


def fixture_lines():
    from effects.infrastructure.sidecar_io import read_sidecar

    for path in sorted((FIXTURES / "gen3-sidecars").rglob("*.provenance.json")):
        sidecar = read_sidecar(path)
        for line in sidecar.lines:
            if line.script_text:
                yield line


def fixture_line(*needles: str):
    for line in fixture_lines():
        if all(n in line.script_text for n in needles):
            return line
    raise AssertionError(f"no fixture line holds {needles}")


def decision_record(records, cost: str):
    """The fixture's decision record whose first candidate costs ``cost``."""
    return next(r for r in records if r.subkind is not None
                and r.subkind.value == "decision"
                and sweeps.candidate_mana(r) == cost)


def probabilities(values) -> None:
    values = np.asarray(values, dtype=float)
    assert values.size and np.all(np.isfinite(values))
    assert np.all((values >= 0.0) & (values <= 1.0))
