"""T1's add-a-card rows and their analysis pieces."""

from __future__ import annotations

import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
from scorer_probes import t1_meansum as t1
from scorer_probes.probe_lib import Context


def _land(produces: str):
    return SimpleNamespace(is_land=True, produces=frozenset(produces))


def test_land_class_against_the_deck_colours():
    assert t1.land_class(_land("RW"), {"W", "U"}) == "on_color_land"
    assert t1.land_class(_land("R"), {"W", "U"}) == "off_color_land"
    assert t1.land_class(_land(""), {"W", "U"}) == "colorless_land"
    assert t1.land_class(SimpleNamespace(is_land=False), {"W"}) == ""


def test_candidates_are_distinct_and_capped_at_random():
    ctx = Context(cid=0, set_code="S", deck=[], avail=Counter("abcdea"), main=(), n_colors=0)
    assert t1.candidates(ctx, 10, random.Random(0)) == ["a", "b", "c", "d", "e"]
    picked = t1.candidates(ctx, 2, random.Random(0))
    assert len(picked) == 2 and picked == sorted(picked)


def test_q_buckets_close_only_the_top_one():
    q = np.array([0.15, 0.05, 0.02, -0.02, np.nan])
    assert t1.Q_BUCKETS[0].select(q).tolist() == [True, True, False, False, False]
    assert t1.Q_BUCKETS[1].select(q).tolist() == [False, False, True, False, False]


def test_delta_rel_removes_each_contexts_mean_delta():
    rows = [{"context_id": 1, "delta_add": 0.5}, {"context_id": 1, "delta_add": -0.5},
            {"context_id": 2, "delta_add": 0.25}]
    t1.add_delta_rel(rows)
    assert [r["delta_rel"] for r in rows] == [0.5, -0.5, 0.0]


def test_positive_adds_count_land_and_any_candidate_per_context(capsys):
    rows = [{"context_id": 1, "delta_add": 0.1, "is_land": 0},
            {"context_id": 1, "delta_add": -0.1, "is_land": 1},
            {"context_id": 2, "delta_add": -0.2, "is_land": 0}]
    t1.PositiveAdds.of(rows).report()
    out = capsys.readouterr().out
    assert "land candidate at delta_add > 0: 0/1 (of 2 contexts; 1 had no land" in out
    assert "(any type) at delta_add > 0: 1/2" in out
