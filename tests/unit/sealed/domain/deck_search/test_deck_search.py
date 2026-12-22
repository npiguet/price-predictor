"""Unit tests for DeckSearch: the decks it builds, its
restarts' starting decks and its simulated annealing."""

from __future__ import annotations

import random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sealed.domain.card_embedding_layout import (
    COLOR_FLAGS,
    FEATURE_COUNT,
    IS_LAND,
    card_colors,
    is_land_embedding,
)
from sealed.domain.deck_search import (
    COLOR_PAIRS_STRATEGY,
    NONLAND_DECK_SIZE,
    DeckSearch,
    DeckSearchSettings,
)
from sealed.domain.deck_search._search import COLOR_PAIRS
from tests.unit.sealed.checkpoint_files import TINY_SCORER, tiny_scorer

D_MODEL = TINY_SCORER.d_model
_IS_LAND_OFFSET = D_MODEL - FEATURE_COUNT + IS_LAND
_COLOR_FLAGS_OFFSET = D_MODEL - FEATURE_COUNT + COLOR_FLAGS.start


def _spell_embedding(*colors: str) -> np.ndarray:
    emb = np.zeros(D_MODEL, dtype=np.float32)
    for c in colors:
        emb[_COLOR_FLAGS_OFFSET + "WUBRG".index(c)] = 1.0
    return emb


def _land_embedding() -> np.ndarray:
    emb = np.zeros(D_MODEL, dtype=np.float32)
    emb[_IS_LAND_OFFSET] = 1.0
    return emb


def _random_pool(n_cards: int = 30, n_lands: int = 0) -> dict[str, np.ndarray]:
    """``n_cards`` cards of random embeddings, the first ``n_lands`` of them lands."""
    rng = np.random.default_rng(0)
    pool = {}
    for i in range(n_cards):
        pool[f"card_{i}"] = rng.standard_normal(D_MODEL).astype(np.float32)
        pool[f"card_{i}"][_IS_LAND_OFFSET] = 1.0 if i < n_lands else 0.0
    return pool


def _build(
    pool: dict[str, np.ndarray], settings: DeckSearchSettings = DeckSearchSettings(),
) -> list[str]:
    """The deck a tiny scorer's search builds from ``pool``."""
    return DeckSearch(tiny_scorer().eval(), pool, settings).build(list(pool))


class TestDeckSearch:
    def test_returns_23_nonlands_when_pool_is_all_spells(self):
        assert len(_build(_random_pool())) == 23

    def test_deck_cards_are_from_pool(self):
        pool = _random_pool()
        for card in _build(pool):
            assert card in pool

    def test_stops_when_no_improvement(self):
        """A greedy search ends well before its 200 iterations: at the best
        deck, where it scores the moves once more and none improves."""
        model = _SumScorer()
        pool = _random_pool()

        deck = DeckSearch(model, pool).build(list(pool))

        assert set(deck) == _highest_cards(pool)
        assert model.batches_scored < 20

    def test_pool_with_lands_can_yield_more_than_23_picks(self):
        """When the pool has lands, deck search may pick some of them in
        addition to 23 nonlands — total picks then exceed 23 by however many
        lands the scorer included."""
        # Strict invariant: at least 23 picks, no more than 23 + n_lands.
        assert 23 <= len(_build(_random_pool(35, n_lands=5))) <= 23 + 5

    def test_deck_holds_23_nonland_invariant(self):
        """With a mixed pool, the picked deck always contains exactly 23
        non-land cards, regardless of how many lands were added."""
        pool = _random_pool(35, n_lands=5)
        nonlands = [name for name in _build(pool) if not is_land_embedding(pool[name])]
        assert len(nonlands) == 23

    def test_falls_back_when_too_few_spells(self):
        """If the pool can't supply 23 nonland cards, the builder returns the whole
        pool unchanged rather than crashing."""
        # 30 cards, 25 of them lands → only 5 nonland cards, far short of 23.
        pool = _random_pool(30, n_lands=25)
        assert sorted(_build(pool)) == sorted(pool)

    @pytest.mark.parametrize(("settings", "runs"), [
        (DeckSearchSettings(restarts=4), 4), (DeckSearchSettings(), 1),
    ])
    def test_the_search_runs_once_per_restart(self, settings, runs):
        """Each run starts from its own shuffle of the pool; one by default."""
        with patch("random.shuffle") as mock_shuffle:
            _build(_random_pool(), settings)
        assert mock_shuffle.call_count == runs

    def test_the_best_restart_s_deck_is_returned(self):
        pool = _random_pool()
        model = _SumScorer()
        random.seed(0)
        search = _Search(model, pool, DeckSearchSettings(restarts=4, max_iterations=0))

        deck = search.build(list(pool))

        scores = [state.best_score for state in search.states]
        assert len(set(scores)) == 4 and scores[0] < max(scores)
        assert _score(model, pool, deck) == pytest.approx(max(scores), abs=1e-4)


def _make_builder(
    pool_embeddings: dict[str, np.ndarray], restarts: int | str,
) -> DeckSearch:
    settings = DeckSearchSettings(restarts=restarts)
    return DeckSearch(tiny_scorer().eval(), pool_embeddings, settings)


class TestRestartsValidation:
    def test_unknown_string_rejected(self):
        with pytest.raises(ValueError, match="restarts string"):
            _make_builder({}, restarts="random-init")

    def test_color_pairs_string_accepted(self):
        builder = _make_builder({}, restarts=COLOR_PAIRS_STRATEGY)
        assert builder._restarts == COLOR_PAIRS_STRATEGY

    def test_integer_clamped_to_one(self):
        builder = _make_builder({}, restarts=0)
        assert builder._restarts == 1

    def test_positive_integer_passed_through(self):
        builder = _make_builder({}, restarts=4)
        assert builder._restarts == 4


class TestColorPairStates:
    """`_color_pair_states` builds one state per pair with a viable on-color
    starting deck. The color filter applies only to the initial 23 nonlands."""

    def _build_pool(
        self,
        per_pair_count: int = 25,
        n_lands: int = 5,
    ) -> tuple[dict[str, np.ndarray], list[str], list[int], list[int]]:
        """Build a pool with ``per_pair_count`` nonland cards in each of the 10 pairs.

        Each pair gets distinct mono-color nonland cards so they don't double-count
        across pairs. Lands are colorless (qualify for every pair).
        """
        pool_embeddings: dict[str, np.ndarray] = {}
        pool_names: list[str] = []
        nonland_pool: list[int] = []

        # Mono-color nonland cards: each color contributes ``per_pair_count`` nonland cards.
        # A WU-pair filter accepts both W and U mono-colors → 2 *
        # per_pair_count eligible. With per_pair_count=25 → 50 eligible per
        # pair, well above the 23 threshold.
        for color in "WUBRG":
            for j in range(per_pair_count):
                name = f"spell_{color}_{j}"
                pool_embeddings[name] = _spell_embedding(color)
                nonland_pool.append(len(pool_names))
                pool_names.append(name)

        land_pool: list[int] = []
        for j in range(n_lands):
            name = f"land_{j}"
            pool_embeddings[name] = _land_embedding()
            land_pool.append(len(pool_names))
            pool_names.append(name)

        return pool_embeddings, pool_names, nonland_pool, land_pool

    def test_produces_one_state_per_pair_when_all_viable(self):
        embs, names, nonlands, lands = self._build_pool(per_pair_count=25)
        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)

        states = builder._init_restart_states(names, nonlands, lands)

        assert len(states) == 10

    def test_each_state_initial_deck_is_on_color(self):
        embs, names, nonlands, lands = self._build_pool(per_pair_count=25)
        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)

        states = builder._init_restart_states(names, nonlands, lands)

        # The pair order matches COLOR_PAIRS, which the implementation iterates
        # in that order for any pair with enough eligible nonland cards.
        for state, pair in zip(states, COLOR_PAIRS):
            assert len(state.deck_nonlands) == NONLAND_DECK_SIZE
            for idx in state.deck_nonlands:
                colors = card_colors(embs[names[idx]])
                assert colors.issubset(pair), (
                    f"deck nonland card {names[idx]} with colors {colors} "
                    f"not subset of pair {pair}"
                )

    def test_nonlands_remaining_includes_off_color(self):
        """The color filter applies only to the initial 23 — every other nonland
        card in the pool is in nonlands_remaining, even off-color cards."""
        embs, names, nonlands, lands = self._build_pool(per_pair_count=25)
        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)

        states = builder._init_restart_states(names, nonlands, lands)

        for state, pair in zip(states, COLOR_PAIRS):
            chosen = set(state.deck_nonlands)
            expected_remaining = [i for i in nonlands if i not in chosen]
            assert sorted(state.nonlands_remaining) == sorted(expected_remaining)
            # At least one off-pair nonland card is in nonlands_remaining (the pool has
            # 5 colors; any 2-color pair leaves 3 colors off-pair).
            off_pair_count = sum(
                1 for i in state.nonlands_remaining
                if not card_colors(embs[names[i]]).issubset(pair)
            )
            assert off_pair_count > 0

    def test_lands_remaining_is_full_land_pool(self):
        embs, names, nonlands, lands = self._build_pool(n_lands=7)
        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)

        states = builder._init_restart_states(names, nonlands, lands)

        for state in states:
            assert state.lands_remaining == lands
            assert state.deck_lands == []

    def test_pair_skipped_when_under_23_eligible_spells(self):
        """If only one mono-color has ≥ 23 cards, the only viable pairs are
        those including that color (4 of 10)."""
        embs: dict[str, np.ndarray] = {}
        names: list[str] = []
        nonlands: list[int] = []
        # 30 W nonland cards, 5 each of U/B/R/G
        for j in range(30):
            name = f"spell_W_{j}"
            embs[name] = _spell_embedding("W")
            nonlands.append(len(names))
            names.append(name)
        for color in "UBRG":
            for j in range(5):
                name = f"spell_{color}_{j}"
                embs[name] = _spell_embedding(color)
                nonlands.append(len(names))
                names.append(name)

        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)
        states = builder._init_restart_states(names, nonlands, [])

        # Only WU, WB, WR, WG can seat 23 W-or-X nonland cards (30 W alone suffices).
        assert len(states) == 4

    def test_falls_back_to_one_random_restart_when_no_pair_viable(self):
        """If no pair has 23 eligible nonland cards, fall back to a single random
        restart instead of returning an empty state list."""
        embs: dict[str, np.ndarray] = {}
        names: list[str] = []
        nonlands: list[int] = []
        # All 5 colors but only 6 nonland cards per color → no pair has 23 eligible.
        # Total 30 nonland cards (>= NONLAND_DECK_SIZE), so the fallback can seat one.
        for color in "WUBRG":
            for j in range(6):
                name = f"spell_{color}_{j}"
                embs[name] = _spell_embedding(color)
                nonlands.append(len(names))
                names.append(name)

        builder = _make_builder(embs, restarts=COLOR_PAIRS_STRATEGY)
        random.seed(0)
        states = builder._init_restart_states(names, nonlands, [])

        assert len(states) == 1
        assert len(states[0].deck_nonlands) == NONLAND_DECK_SIZE


class _SumScorer(torch.nn.Module):
    """Scores a deck by the sum of its cards' first numbers, so its best deck
    is known: the 23 cards with the highest."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.batches_scored = 0

    def normalize_features(self, cards: torch.Tensor) -> torch.Tensor:
        return cards

    def forward_prenormalized(self, cards: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.batches_scored += 1
        return self.weight * (cards[..., 0] * mask).sum(dim=1, keepdim=True)


class _Search(DeckSearch):
    """A search that keeps its restarts' states, to read after ``build``."""

    def _init_restart_states(self, pool_names, nonland_pool, land_pool):
        self.states = super()._init_restart_states(pool_names, nonland_pool, land_pool)
        self.starting_deck = [pool_names[i] for i in self.states[0].deck_nonlands]
        return self.states


def _highest_cards(pool: dict[str, np.ndarray]) -> set[str]:
    """The best deck of ``pool`` by :class:`_SumScorer`."""
    return set(sorted(pool, key=lambda name: pool[name][0])[-NONLAND_DECK_SIZE:])


def _score(model: torch.nn.Module, embeddings: dict[str, np.ndarray], deck: list[str]) -> float:
    cards = torch.from_numpy(np.stack([embeddings[name] for name in deck]))[None]
    with torch.no_grad():
        return model.forward_prenormalized(
            model.normalize_features(cards), torch.ones(1, len(deck), dtype=torch.bool),
        ).item()


#: ``build-decks``' default annealing.
_ANNEALING = DeckSearchSettings(temperature=0.8, cooling=0.85)


class TestSimulatedAnnealing:
    """A pool of 26 nonland cards, so an iteration scores 23 x 3 moves."""

    @pytest.fixture
    def pool(self) -> dict[str, np.ndarray]:
        random.seed(0)
        torch.manual_seed(0)
        return _random_pool(26)

    def test_the_deck_is_legal_and_no_worse_than_the_starting_one(self, pool):
        model = tiny_scorer().eval()
        search = _Search(model, pool, _ANNEALING)

        deck = search.build(list(pool))

        assert len(set(deck)) == len(deck) == NONLAND_DECK_SIZE
        assert set(deck) <= set(pool)
        assert _score(model, pool, deck) > _score(model, pool, search.starting_deck)

    def test_the_best_deck_is_returned_when_the_last_one_is_worse(self, pool):
        """At a temperature that never cools the search wanders to its end."""
        model = _SumScorer()
        search = _Search(
            model, pool, DeckSearchSettings(temperature=5.0, cooling=1.0, max_iterations=30),
        )

        deck = search.build(list(pool))

        (state,) = search.states
        last_deck = [list(pool)[i] for i in state.deck_nonlands]
        assert _score(model, pool, last_deck) < _score(model, pool, deck) - 0.1
        assert _score(model, pool, deck) == pytest.approx(state.best_score, abs=1e-4)

    def test_it_cools_to_greedy_and_stops_at_the_best_deck(self, pool):
        model = _SumScorer()

        deck = DeckSearch(model, pool, _ANNEALING).build(list(pool))

        assert set(deck) == _highest_cards(pool)
        # Greedy from 0.8 * 0.85 ** 42 < 1e-3 on, a few swaps from the best deck.
        assert 42 <= model.batches_scored < 60
