"""Builder-validation statistics (FR-042, SC-007)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from draft.application.validate_builder import compute_diagnostic
from draft.infrastructure.cli import build_parser
from draft.infrastructure.cli_validate_builder import run_validate_builder


def test_perfect_rank_agreement() -> None:
    picker = [1.0, 2.0, 3.0, 4.0, 5.0]
    search = [1.5, 2.5, 3.5, 4.5, 5.5]  # search uniformly 0.5 above, same ranking
    search2 = [1.4, 2.6, 3.4, 4.6, 5.4]
    diag = compute_diagnostic(picker, search, search2)
    assert math.isclose(diag.picker_vs_search_spearman, 1.0)
    assert math.isclose(diag.gap_median, 0.5)
    assert math.isclose(diag.gap_iqr, 0.0)
    assert diag.n_pools == 5


def test_gap_median_and_iqr() -> None:
    picker = [0.0, 0.0, 0.0, 0.0]
    search = [1.0, 2.0, 3.0, 4.0]      # gaps = 1,2,3,4
    search2 = [1.0, 2.0, 3.0, 4.0]
    diag = compute_diagnostic(picker, search, search2)
    # median of [1,2,3,4] = 2.5; IQR = Q3 - Q1 = 3.25 - 1.75 = 1.5
    assert math.isclose(diag.gap_median, 2.5)
    assert math.isclose(diag.gap_iqr, 1.5)


def test_search_vs_search_reference_is_independent_of_picker() -> None:
    picker = [5.0, 4.0, 3.0, 2.0, 1.0]          # anti-correlated with search
    search = [1.0, 2.0, 3.0, 4.0, 5.0]
    search2 = [1.0, 2.0, 3.0, 4.0, 5.0]              # search tracks itself perfectly
    diag = compute_diagnostic(picker, search, search2)
    assert math.isclose(diag.picker_vs_search_spearman, -1.0)
    assert math.isclose(diag.search_vs_search_spearman, 1.0)


def test_single_pool_correlation_is_nan() -> None:
    diag = compute_diagnostic([1.0], [1.0], [1.0])
    assert math.isnan(diag.picker_vs_search_spearman)
    assert math.isnan(diag.search_vs_search_spearman)


def test_matches_scipy_on_noisy_data() -> None:
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    picker = list(rng.standard_normal(50))
    search = list(np.asarray(picker) + rng.standard_normal(50) * 0.3)
    search2 = list(np.asarray(picker) + rng.standard_normal(50) * 0.3)
    diag = compute_diagnostic(picker, search, search2)
    expected, _ = spearmanr(picker, search)
    assert math.isclose(diag.picker_vs_search_spearman, float(expected))


# ── CLI subcommand wiring ─────────────────────────────────────────────────────

def test_validate_builder_subcommand_dispatches() -> None:
    args = build_parser().parse_args(
        ["validate-builder", "--pools-from", "output/draft/drafts.jsonl",
         "--scorer-checkpoint", "s.pt", "--picker-checkpoint", "p.pt",
         "--cards-path", "cards", "--n-pools", "50"]
    )
    assert args.func is run_validate_builder
    assert args.pools_from == "output/draft/drafts.jsonl"
    assert args.n_pools == 50
    assert args.fresh_pools is False


def test_validate_builder_requires_a_pool_source() -> None:
    # --pools-from and --fresh-pools are a required mutually-exclusive group.
    with pytest.raises(SystemExit):
        build_parser().parse_args(["validate-builder"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["validate-builder", "--pools-from", "x", "--fresh-pools"]
        )
