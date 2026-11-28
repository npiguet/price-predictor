"""The probe types' rung-3 scores a half's scorecard holds."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from effect_knowledge_probes import labels
from effect_knowledge_probes.probe_stages import _probe_scores


def _item(kind, y, rung3):
    return SimpleNamespace(kind=kind, y=np.array(y, dtype=float), rung3=np.array(rung3))


def test_a_probe_type_with_a_reading_that_is_not_finite_is_counted_and_floored() -> None:
    scores = _probe_scores({
        "dies": _item(labels.BINARY, [0, 1, 1], [0.1, 0.9, np.nan]),
        "damage_taken": _item("amount", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
    })
    assert scores["dies"]["non_finite"] == 1
    assert scores["dies"]["rescaled"] == -1.0
    assert scores["damage_taken"]["non_finite"] == 0
    assert scores["damage_taken"]["score"] == 1.0
