"""Aggregate a scorer playtest's match outcomes into a typed result."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sealed.domain.match import Side, match_winner


@dataclass(frozen=True)
class PlaytestOutcome:
    """One match of a scorer playtest: the scorer deck's (A) wins and the forge-best
    deck's (B) wins (best-of-N)."""

    wins_a: int
    wins_b: int

    @property
    def total_games(self) -> int:
        return self.wins_a + self.wins_b

    @property
    def winner(self) -> Side | None:
        return match_winner(self.wins_a, self.wins_b)


@dataclass(frozen=True)
class PlaytestResults:
    """Per-pool and aggregate win rates of a scorer playtest over N pools, every
    scorer deck (A) having played every forge-best deck (B).

    Each rate is computed at two granularities:
    - **Per-game**: fraction of individual games won (e.g. 4 of 7 games in a
      Bo7 match).
    - **Per-match**: fraction of matches won outright (A wins a match iff
      `wins_a > wins_b`).
    """

    n_pools: int
    n_matches: int
    total_games: int

    scorer_deck_win_rates: list[float]
    forge_best_deck_win_rates: list[float]
    pool_deltas: list[float]
    scorer_aggregate_win_rate: float
    forge_best_aggregate_win_rate: float

    scorer_deck_match_win_rates: list[float]
    forge_best_deck_match_win_rates: list[float]
    pool_match_deltas: list[float]
    scorer_aggregate_match_win_rate: float
    forge_best_aggregate_match_win_rate: float

    @classmethod
    def empty(cls, n_pools: int, n_matches: int, total_games: int) -> PlaytestResults:
        return cls(
            n_pools=n_pools,
            n_matches=n_matches,
            total_games=total_games,
            scorer_deck_win_rates=[],
            forge_best_deck_win_rates=[],
            pool_deltas=[],
            scorer_aggregate_win_rate=0.0,
            forge_best_aggregate_win_rate=0.0,
            scorer_deck_match_win_rates=[],
            forge_best_deck_match_win_rates=[],
            pool_match_deltas=[],
            scorer_aggregate_match_win_rate=0.0,
            forge_best_aggregate_match_win_rate=0.0,
        )

    def format_report(self) -> str:
        lines = [
            "",
            "=== Scorer Playtest Results ===",
            f"Pools: {self.n_pools}  |  Matches: {self.n_matches}  |  Games: {self.total_games}",
            "",
            f"{'':<31}{'Per-game':>10}{'Per-match':>12}",
            f"{'Scorer aggregate win rate:':<31}"
            f"{self.scorer_aggregate_win_rate:>10.1%}"
            f"{self.scorer_aggregate_match_win_rate:>12.1%}",
            f"{'Forge-best aggregate win rate:':<31}"
            f"{self.forge_best_aggregate_win_rate:>10.1%}"
            f"{self.forge_best_aggregate_match_win_rate:>12.1%}",
        ]

        if self.scorer_deck_win_rates:
            lines.append("")
            lines.append("Per-pool comparison (scorer vs forge-best from the same pool):")
            lines.append(
                f"{'':<11}{'------- per-game -------':<33}{'------- per-match -------'}"
            )
            lines.append(
                f"{'':<11}"
                f"{'scorer':>7}{'forge-best':>11}{'pool delta':>12}   "
                f"{'scorer':>7}{'forge-best':>11}{'pool delta':>12}"
            )
            for i in range(len(self.scorer_deck_win_rates)):
                ar = self.scorer_deck_win_rates[i]
                br = self.forge_best_deck_win_rates[i]
                d = self.pool_deltas[i]
                am = self.scorer_deck_match_win_rates[i]
                bm = self.forge_best_deck_match_win_rates[i]
                dm = self.pool_match_deltas[i]
                lines.append(
                    f"  Pool {i + 1:2d}: "
                    f"{ar:>7.1%}{br:>11.1%}{_signed_pct(d):>12}   "
                    f"{am:>7.1%}{bm:>11.1%}{_signed_pct(dm):>12}"
                )
            mean_delta = sum(self.pool_deltas) / len(self.pool_deltas)
            mean_match_delta = (
                sum(self.pool_match_deltas) / len(self.pool_match_deltas)
            )
            lines.append(
                f"Mean pool delta:  per-game {_signed_pct(mean_delta)}"
                f"   per-match {_signed_pct(mean_match_delta)}"
            )

        return "\n".join(lines)


def _signed_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1%}"


def aggregate_results(outcome_files: list[Path], n_pools: int) -> PlaytestResults:
    """Aggregate a scorer playtest's match outcomes from per-worker outcome files.

    Outcomes are written in row-major order: match index ``k`` corresponds to
    A deck ``k // n_pools`` vs B deck ``k % n_pools``.
    """
    outcomes = _read_outcomes(outcome_files)
    n_matches = len(outcomes)
    total_games = sum(o.total_games for o in outcomes)

    if n_pools == 0 or n_matches == 0:
        return PlaytestResults.empty(n_pools, n_matches, total_games)

    games = _WinRates.of(outcomes, n_pools, _game_credit)
    matches = _WinRates.of(outcomes, n_pools, _match_credit)
    return PlaytestResults(
        n_pools=n_pools,
        n_matches=n_matches,
        total_games=total_games,
        scorer_deck_win_rates=games.scorer_deck_rates,
        forge_best_deck_win_rates=games.forge_best_deck_rates,
        pool_deltas=games.pool_deltas,
        scorer_aggregate_win_rate=games.scorer_aggregate,
        forge_best_aggregate_win_rate=games.forge_best_aggregate,
        scorer_deck_match_win_rates=matches.scorer_deck_rates,
        forge_best_deck_match_win_rates=matches.forge_best_deck_rates,
        pool_match_deltas=matches.pool_deltas,
        scorer_aggregate_match_win_rate=matches.scorer_aggregate,
        forge_best_aggregate_match_win_rate=matches.forge_best_aggregate,
    )


def _read_outcomes(outcome_files: list[Path]) -> list[PlaytestOutcome]:
    return [o for f in outcome_files if f.exists() for o in _outcomes_in(f)]


def _outcomes_in(outcome_file: Path) -> list[PlaytestOutcome]:
    lines = outcome_file.read_text(encoding="utf-8").strip().splitlines()
    rows = [line.strip().split(";") for line in lines if line.strip()]
    return [PlaytestOutcome(int(parts[0]), int(parts[1])) for parts in rows]


@dataclass(frozen=True)
class _Credit:
    """What one match contributes at one granularity: the scorer deck's (A) wins,
    the forge-best deck's (B) wins, and how many units (games or matches) it held."""

    a_won: int
    b_won: int
    played: int


def _game_credit(outcome: PlaytestOutcome) -> _Credit:
    return _Credit(outcome.wins_a, outcome.wins_b, outcome.total_games)


def _match_credit(outcome: PlaytestOutcome) -> _Credit:
    winner = outcome.winner
    return _Credit(int(winner is Side.A), int(winner is Side.B), 1)


@dataclass(frozen=True)
class _WinRates:
    """A playtest's win rates at one granularity (per game or per match)."""

    scorer_deck_rates: list[float]
    forge_best_deck_rates: list[float]
    pool_deltas: list[float]
    scorer_aggregate: float
    forge_best_aggregate: float

    @classmethod
    def of(
        cls,
        outcomes: list[PlaytestOutcome],
        n_pools: int,
        credit: Callable[[PlaytestOutcome], _Credit],
    ) -> _WinRates:
        credits = [credit(o) for o in outcomes]
        a_rates, b_rates = _deck_rates_per_pool(credits, n_pools)
        played = max(sum(c.played for c in credits), 1)
        return cls(
            scorer_deck_rates=a_rates,
            forge_best_deck_rates=b_rates,
            pool_deltas=[a - b for a, b in zip(a_rates, b_rates)],
            scorer_aggregate=sum(c.a_won for c in credits) / played,
            forge_best_aggregate=sum(c.b_won for c in credits) / played,
        )


def _deck_rates_per_pool(
    credits: list[_Credit], n_pools: int,
) -> tuple[list[float], list[float]]:
    """Per-pool rates of the A decks and the B decks: match ``k`` plays A deck
    ``k // n_pools`` against B deck ``k % n_pools``."""
    a_won = [0] * n_pools
    a_played = [0] * n_pools
    b_won = [0] * n_pools
    b_played = [0] * n_pools

    for k, c in enumerate(credits):
        i, j = divmod(k, n_pools)
        a_won[i] += c.a_won
        a_played[i] += c.played
        b_won[j] += c.b_won
        b_played[j] += c.played

    return _ratios(a_won, a_played), _ratios(b_won, b_played)


def _ratios(won: list[int], played: list[int]) -> list[float]:
    return [w / max(p, 1) for w, p in zip(won, played)]
