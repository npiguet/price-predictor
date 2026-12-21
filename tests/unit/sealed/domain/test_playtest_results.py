"""Unit tests for PlaytestResults aggregation and reporting."""

from __future__ import annotations

import pytest

from sealed.domain.playtest_results import PlaytestResults, aggregate_results


def _aggregates(result: PlaytestResults) -> tuple[float, float, float, float]:
    """The four aggregate rates: scorer and forge-best per game, then per match."""
    return (
        result.scorer_aggregate_win_rate,
        result.forge_best_aggregate_win_rate,
        result.scorer_aggregate_match_win_rate,
        result.forge_best_aggregate_match_win_rate,
    )


def _report(counts: tuple[int, int, int], per_game: tuple, per_match: tuple) -> str:
    """Format the report of a hand-built result.

    ``counts`` is ``(n_pools, n_matches, total_games)``; ``per_game`` and
    ``per_match`` are each ``(scorer deck rates, forge-best deck rates,
    pool deltas, scorer aggregate, forge-best aggregate)``.
    """
    n_pools, n_matches, total_games = counts
    scorer, forge_best, deltas, scorer_agg, forge_best_agg = per_game
    m_scorer, m_forge_best, m_deltas, m_scorer_agg, m_forge_best_agg = per_match
    return PlaytestResults(
        n_pools=n_pools,
        n_matches=n_matches,
        total_games=total_games,
        scorer_deck_win_rates=scorer,
        forge_best_deck_win_rates=forge_best,
        pool_deltas=deltas,
        scorer_aggregate_win_rate=scorer_agg,
        forge_best_aggregate_win_rate=forge_best_agg,
        scorer_deck_match_win_rates=m_scorer,
        forge_best_deck_match_win_rates=m_forge_best,
        pool_match_deltas=m_deltas,
        scorer_aggregate_match_win_rate=m_scorer_agg,
        forge_best_aggregate_match_win_rate=m_forge_best_agg,
    ).format_report()


class TestResultAggregation:
    def test_single_pool_a_wins(self, tmp_path):
        outcomes = tmp_path / "outcomes.txt"
        outcomes.write_text("2;0\n", encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=1)
        assert result.n_pools == 1
        assert result.n_matches == 1
        assert result.total_games == 2
        assert result.scorer_deck_win_rates == pytest.approx([1.0])
        assert result.forge_best_deck_win_rates == pytest.approx([0.0])
        assert result.pool_deltas == pytest.approx([1.0])
        assert result.scorer_aggregate_win_rate == pytest.approx(1.0)
        assert result.forge_best_aggregate_win_rate == pytest.approx(0.0)
        assert result.scorer_deck_match_win_rates == pytest.approx([1.0])
        assert result.forge_best_deck_match_win_rates == pytest.approx([0.0])
        assert result.pool_match_deltas == pytest.approx([1.0])
        assert result.scorer_aggregate_match_win_rate == pytest.approx(1.0)
        assert result.forge_best_aggregate_match_win_rate == pytest.approx(0.0)

    def test_single_pool_b_wins(self, tmp_path):
        outcomes = tmp_path / "outcomes.txt"
        outcomes.write_text("0;2\n", encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=1)
        assert result.scorer_deck_win_rates == pytest.approx([0.0])
        assert result.forge_best_deck_win_rates == pytest.approx([1.0])
        assert result.pool_deltas == pytest.approx([-1.0])
        assert result.scorer_aggregate_win_rate == pytest.approx(0.0)
        assert result.forge_best_aggregate_win_rate == pytest.approx(1.0)
        assert result.scorer_aggregate_match_win_rate == pytest.approx(0.0)
        assert result.forge_best_aggregate_match_win_rate == pytest.approx(1.0)

    def test_aggregate_multiple_files(self, tmp_path):
        f1 = tmp_path / "out1.txt"
        f2 = tmp_path / "out2.txt"
        f1.write_text("2;0\n2;0\n", encoding="utf-8")
        f2.write_text("2;0\n2;0\n", encoding="utf-8")
        result = aggregate_results([f1, f2], n_pools=2)
        assert result.n_matches == 4
        assert _aggregates(result) == pytest.approx((1.0, 0.0, 1.0, 0.0))

    def test_pool_delta(self, tmp_path):
        outcomes = tmp_path / "outcomes.txt"
        outcomes.write_text("2;0\n2;0\n0;2\n0;2\n", encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=2)

        assert result.scorer_deck_win_rates[0] == pytest.approx(1.0)
        assert result.scorer_deck_win_rates[1] == pytest.approx(0.0)
        assert result.forge_best_deck_win_rates[0] == pytest.approx(0.5)
        assert result.forge_best_deck_win_rates[1] == pytest.approx(0.5)
        assert result.pool_deltas[0] == pytest.approx(0.5)
        assert result.pool_deltas[1] == pytest.approx(-0.5)

        assert result.scorer_deck_match_win_rates[0] == pytest.approx(1.0)
        assert result.scorer_deck_match_win_rates[1] == pytest.approx(0.0)
        assert result.forge_best_deck_match_win_rates[0] == pytest.approx(0.5)
        assert result.forge_best_deck_match_win_rates[1] == pytest.approx(0.5)
        assert result.pool_match_deltas[0] == pytest.approx(0.5)
        assert result.pool_match_deltas[1] == pytest.approx(-0.5)

    def test_aggregate_win_rates(self, tmp_path):
        outcomes = tmp_path / "outcomes.txt"
        lines = "\n".join(["2;0"] * 9) + "\n"
        outcomes.write_text(lines, encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=3)
        assert result.n_matches == 9
        assert result.total_games == 18
        assert _aggregates(result) == pytest.approx((1.0, 0.0, 1.0, 0.0))

    def test_match_rate_amplifies_game_rate(self, tmp_path):
        """A wins 4-3 in every match: 4/7 ≈ 57.1% per game, 100% per match."""
        outcomes = tmp_path / "outcomes.txt"
        outcomes.write_text("4;3\n", encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=1)
        assert result.scorer_aggregate_win_rate == pytest.approx(4 / 7)
        assert result.forge_best_aggregate_win_rate == pytest.approx(3 / 7)
        assert result.scorer_aggregate_match_win_rate == pytest.approx(1.0)
        assert result.forge_best_aggregate_match_win_rate == pytest.approx(0.0)

    def test_match_rate_vs_game_rate_differ_on_close_matches(self, tmp_path):
        """2x2 playtest, A wins every match 4-3.
        Per-game: 16/28 = 57.1%, per-match: 4/4 = 100%."""
        outcomes = tmp_path / "outcomes.txt"
        outcomes.write_text("4;3\n4;3\n4;3\n4;3\n", encoding="utf-8")
        result = aggregate_results([outcomes], n_pools=2)
        assert result.scorer_aggregate_win_rate == pytest.approx(16 / 28)
        assert result.scorer_aggregate_match_win_rate == pytest.approx(1.0)

    def test_empty_files_return_zeros(self, tmp_path):
        nonexistent = tmp_path / "does_not_exist.txt"
        result = aggregate_results([nonexistent], n_pools=3)
        assert result.n_matches == 0
        assert result.total_games == 0
        assert result.scorer_aggregate_win_rate == pytest.approx(0.0)
        assert result.forge_best_aggregate_win_rate == pytest.approx(0.0)
        assert result.scorer_aggregate_match_win_rate == pytest.approx(0.0)
        assert result.forge_best_aggregate_match_win_rate == pytest.approx(0.0)
        assert result.scorer_deck_win_rates == []
        assert result.forge_best_deck_win_rates == []
        assert result.scorer_deck_match_win_rates == []
        assert result.forge_best_deck_match_win_rates == []


class TestFormatReport:
    def test_includes_pool_count_and_aggregate(self):
        report = _report(
            (2, 4, 8),
            per_game=([1.0, 0.5], [0.0, 0.5], [1.0, 0.0], 0.75, 0.25),
            per_match=([1.0, 0.5], [0.0, 0.5], [1.0, 0.0], 0.75, 0.25),
        )
        assert "Pools: 2" in report
        assert "Matches: 4" in report
        assert "75.0%" in report
        assert "25.0%" in report
        assert "Per-game" in report
        assert "Per-match" in report

    def test_distinct_game_and_match_rates_both_render(self):
        """A wins every game 4-3: per-game 57.1%, per-match 100%."""
        report = _report(
            (1, 4, 28),
            per_game=([4 / 7], [3 / 7], [1 / 7], 4 / 7, 3 / 7),
            per_match=([1.0], [0.0], [1.0], 1.0, 0.0),
        )
        assert "57.1%" in report
        assert "100.0%" in report
        assert "Mean pool delta" in report
        assert "per-game" in report
        assert "per-match" in report

    def test_empty_result_omits_per_pool_section(self):
        result = PlaytestResults.empty(n_pools=3, n_matches=0, total_games=0)
        report = result.format_report()
        assert "Per-pool comparison" not in report
