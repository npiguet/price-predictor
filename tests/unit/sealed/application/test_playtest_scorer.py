"""Unit tests for the scorer playtest: its deck pairs, its round-robin match
files, its pools and the checkpoint it loads."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from price_predictor.domain.entities import TransformerConfig
from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel
from sealed.application.deck_building import Builder
from sealed.application.playtest_scorer import (
    ScorerPlaytestUseCase,
    build_deck_pairs,
    write_round_robin_matches,
)
from sealed.domain.deck_scorer import DeckScorer
from tests.unit.sealed.checkpoint_files import (
    TINY_SCORER,
    save_scorer_checkpoint,
    tiny_scorer,
)


class TestWriteRoundRobinMatches:
    @staticmethod
    def _written(decks: tuple[list[list[str]], list[list[str]]], workers: int, work_dir: Path):
        """The match lines of each worker's file, for the A- and the B-``decks``."""
        files = write_round_robin_matches(*decks, n_workers=workers, work_dir=work_dir)
        return [
            [line for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
            for file in files
        ]

    @staticmethod
    def _three_decks(side: str) -> list[list[str]]:
        return [[f"{side}{deck}_card_{i}" for i in range(5)] for deck in range(3)]

    def test_generates_n_squared_lines(self, tmp_path):
        """3 A-decks × 3 B-decks = 9 total match lines."""
        decks = self._three_decks("a"), self._three_decks("b")
        (lines,) = self._written(decks, 1, tmp_path)
        assert len(lines) == 9

    def test_row_major_order(self, tmp_path):
        """First line is A0 vs B0, second is A0 vs B1."""
        decks = [["a0"], ["a1"]], [["b0"], ["b1"]]
        assert self._written(decks, 1, tmp_path) == [["a0;b0", "a0;b1", "a1;b0", "a1;b1"]]

    def test_splits_into_per_worker_files(self, tmp_path):
        """9 matches across 2 workers are split ~evenly."""
        decks = self._three_decks("a"), self._three_decks("b")
        assert [len(lines) for lines in self._written(decks, 2, tmp_path)] == [5, 4]


class _EmbeddedCardsLocator:
    """A locator holding an embedding for the named cards only, and no card
    text (the manabase then splits the basics over the five colors)."""

    def __init__(self, embedded: set[str]):
        self._embeddings = {
            name: np.random.randn(TINY_SCORER.d_model).astype(np.float32) for name in embedded
        }

    def embedding(self, name: str):
        emb = self._embeddings.get(name)
        return None if emb is None else emb.copy()

    def text(self, name: str):
        return None


class _PoolEchoConnector:
    """A forge-best builder whose deck for a pool is that pool's first card."""

    def __init__(self):
        self.pools_sent: list[list[str]] = []

    def build_forge_best_decks(self, pools):
        self.pools_sent = pools
        return [[pool[0]] for pool in pools]


def _pool_of(card: str) -> str:
    return card.split("_")[0]


class TestBuildDeckPairs:
    def test_short_pool_between_good_pools_is_skipped_for_both_sides(self):
        """Pool p1 has only 10 embedded cards, short of the 23 a scorer deck
        needs: neither side builds a deck for it, and the decks of p0 and p2
        stay paired, each A-deck with the B-deck of its own pool."""
        pools = [[f"p{p}_card_{i}" for i in range(30)] for p in range(3)]
        embedded = {
            name for p, pool in enumerate(pools)
            for name in (pool[:10] if p == 1 else pool)
        }
        connector = _PoolEchoConnector()

        a_decks, b_decks = build_deck_pairs(
            Builder.searching(tiny_scorer().eval(), _EmbeddedCardsLocator(embedded)),
            pools, connector,
        )

        assert connector.pools_sent == [pools[0], pools[2]]
        assert len(a_decks) == len(b_decks) == 2
        for a_deck, b_deck, pool_id in zip(a_decks, b_decks, ["p0", "p2"]):
            nonlands = {_pool_of(c) for c in a_deck if c.startswith("p")}
            assert nonlands == {pool_id}
            assert _pool_of(b_deck[0]) == pool_id


class TestGeneratePools:
    """The Java pool worker draws the set; the playtest reads its pools back."""

    @staticmethod
    def _fake_generate(set_code, n_pools, pools_path, *, one_random_set):
        drawn = set_code or "MKM"
        pools_path.mkdir()
        (pools_path / "pools.txt").write_text(
            "".join(f"{drawn};a{i}|b{i}\n" for i in range(n_pools)), encoding="utf-8",
        )
        return 0

    @pytest.fixture
    def generate(self):
        with patch(
            "sealed.application.playtest_scorer.PlaytestConnector.generate_pools",
            side_effect=self._fake_generate,
        ) as generate:
            yield generate

    def test_no_set_asks_the_worker_for_one_random_set(self, tmp_path, generate):
        pools = ScorerPlaytestUseCase()._generate_pools(2, tmp_path, None)
        generate.assert_called_once_with(
            None, 2, tmp_path / "pools", one_random_set=True,
        )
        assert pools == [["a0", "b0"], ["a1", "b1"]]

    def test_a_named_set_reaches_the_worker_as_given(self, tmp_path, generate):
        ScorerPlaytestUseCase()._generate_pools(1, tmp_path, "RVR")
        generate.assert_called_once_with(
            "RVR", 1, tmp_path / "pools", one_random_set=False,
        )


class TestPlaytestScorerToleratesPhaseBCheckpoints:
    """The playtest-scorer loader ignores Phase B-only keys
    (`encoder_state_dict`, `encoder_config`, `training_config`) so the same code
    path scores Phase A and Phase B checkpoints identically (SC-003)."""

    def test_load_phase_b_checkpoint(self, tmp_path):
        encoder_cfg = TransformerConfig(
            d_model=16, n_layers=1, n_heads=2, ff_dim=32,
            max_seq_len=8, vocab_size=32, dropout=0.0,
        )
        encoder = CardPriceTransformerModel(encoder_cfg)
        path = tmp_path / "phase_b.pt"
        save_scorer_checkpoint(
            path, tiny_scorer(), encoder, epoch=3, best_scorer_accuracy=0.7,
            training_config={"lr": 1e-5, "card_encoder_lr": 1e-7},
        )
        loaded_model = ScorerPlaytestUseCase()._load_model(path)
        assert isinstance(loaded_model, DeckScorer)
        assert loaded_model.config == TINY_SCORER
