"""The builder diagnostic's statistics (FR-042, SC-007) and the pools it is made over."""

from __future__ import annotations

import math

import numpy as np

from draft.application.validate_builder import _corpus_pools, _diagnose, _fresh_draft_pools
from draft.infrastructure.drafts_corpus import append_record
from tests.unit.draft.fake_worker import FakeDraftWorker, transcript
from tests.unit.draft.pods import pod


def test_perfect_rank_agreement() -> None:
    picker = [1.0, 2.0, 3.0, 4.0, 5.0]
    search = [1.5, 2.5, 3.5, 4.5, 5.5]  # search uniformly 0.5 above, same ranking
    search2 = [1.4, 2.6, 3.4, 4.6, 5.4]
    diag = _diagnose(picker, search, search2)
    assert math.isclose(diag.picker_vs_search_spearman, 1.0)
    assert math.isclose(diag.gap_median, 0.5)
    assert math.isclose(diag.gap_iqr, 0.0)
    assert diag.n_pools == 5


def test_gap_median_and_iqr() -> None:
    picker = [0.0, 0.0, 0.0, 0.0]
    search = [1.0, 2.0, 3.0, 4.0]      # gaps = 1,2,3,4
    search2 = [1.0, 2.0, 3.0, 4.0]
    diag = _diagnose(picker, search, search2)
    # median of [1,2,3,4] = 2.5; IQR = Q3 - Q1 = 3.25 - 1.75 = 1.5
    assert math.isclose(diag.gap_median, 2.5)
    assert math.isclose(diag.gap_iqr, 1.5)


def test_search_vs_search_reference_is_independent_of_picker() -> None:
    picker = [5.0, 4.0, 3.0, 2.0, 1.0]          # anti-correlated with search
    search = [1.0, 2.0, 3.0, 4.0, 5.0]
    search2 = [1.0, 2.0, 3.0, 4.0, 5.0]              # search tracks itself perfectly
    diag = _diagnose(picker, search, search2)
    assert math.isclose(diag.picker_vs_search_spearman, -1.0)
    assert math.isclose(diag.search_vs_search_spearman, 1.0)


def test_single_pool_correlation_is_nan() -> None:
    diag = _diagnose([1.0], [1.0], [1.0])
    assert math.isnan(diag.picker_vs_search_spearman)
    assert math.isnan(diag.search_vs_search_spearman)


def test_matches_scipy_on_noisy_data() -> None:
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    picker = list(rng.standard_normal(50))
    search = list(np.asarray(picker) + rng.standard_normal(50) * 0.3)
    search2 = list(np.asarray(picker) + rng.standard_normal(50) * 0.3)
    diag = _diagnose(picker, search, search2)
    expected, _ = spearmanr(picker, search)
    assert math.isclose(diag.picker_vs_search_spearman, float(expected))


# ── the pools ────────────────────────────────────────────────────────────────

def test_a_corpus_gives_its_drafters_pools_up_to_the_limit(tmp_path) -> None:
    with open(tmp_path / "d.jsonl", "w", encoding="utf-8") as out:
        for draft_id in ("d1", "d2"):
            append_record(out, pod("gen-1", "gen-3", draft_id=draft_id))
    pools = _corpus_pools(tmp_path / "d.jsonl", 3)
    assert [len(pool) for pool in pools] == [6, 6, 6]
    assert pools[0] == pools[2] != pools[1]


def test_fresh_pools_are_drafted_until_there_are_enough(monkeypatch, capsys) -> None:
    """A worker that dies is replaced, and every one of them is stopped."""
    dying = FakeDraftWorker([transcript("d1")])
    second = FakeDraftWorker([transcript("d2"), transcript("d3")])
    workers, launches = iter([dying, second]), []

    def start(launch):
        launches.append(launch)
        return next(workers)

    monkeypatch.setattr("draft.application.validate_builder.start_draft_worker", start)
    assert len(_fresh_draft_pools("BLB", 3)) == 3
    assert dying.stopped and second.stopped
    assert next(second.unread).draft_id == "d3"
    assert launches[0].set_code == "BLB"
    assert launches[0].agent_mix == [("forge-full", 6), ("forge-r30", 1), ("forge-r100", 1)]
    assert "collected 3 pools from 2 drafts" in capsys.readouterr().out
