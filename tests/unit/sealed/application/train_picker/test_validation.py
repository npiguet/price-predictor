"""Unit tests for the picker validation's auditor correlation and distributional summaries."""

from __future__ import annotations

import numpy as np
import pytest

from sealed.application.train_picker._pools import (
    PoolCardFlags,
    PreparedPool,
)
from sealed.domain.card_embedding_layout import FEATURE_COUNT
from sealed.domain.deck_search import NONLAND_DECK_SIZE
from tests.unit.sealed.application.train_picker.train_picker_support import (
    WIDTH,
)

# --------------------------------------------------------------------------- #
# US3: audits + distributional summaries
# --------------------------------------------------------------------------- #

class TestAuditCorrelation:
    def test_spearman_perfect_and_inverse(self):
        from sealed.application.train_picker._validation import _auditor_correlation
        assert _auditor_correlation(
            np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0]),
        ) == pytest.approx(1.0)
        assert _auditor_correlation(
            np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]),
        ) == pytest.approx(-1.0)


class TestDistribSummaries:
    def _emb(self, *, color_idx, mana_value, power, toughness):
        from sealed.domain.card_embedding_layout import (
            COLOR_FLAGS,
            MANA_VALUE,
            POWER,
            TOUGHNESS,
        )
        emb = np.zeros(WIDTH, dtype=np.float32)
        emb[-FEATURE_COUNT + COLOR_FLAGS.start + color_idx] = 1.0
        emb[-FEATURE_COUNT + MANA_VALUE] = mana_value
        emb[-FEATURE_COUNT + POWER] = power
        emb[-FEATURE_COUNT + TOUGHNESS] = toughness
        return emb

    def test_summaries(self):
        from sealed.application.train_picker._validation import _distrib_summaries
        cards = np.stack([
            self._emb(color_idx=0, mana_value=2, power=2, toughness=2),  # W creature
            self._emb(color_idx=1, mana_value=4, power=0, toughness=0),  # U noncreature
            self._emb(color_idx=0, mana_value=6, power=3, toughness=3),  # W creature
        ])
        is_creature = np.array([True, False, True])
        pools = [PreparedPool(
            "SET", ["a", "b", "c"], cards, PoolCardFlags(np.zeros(3, dtype=bool), is_creature),
        )]
        summary = _distrib_summaries(pools, [[0, 1, 2]])
        assert summary.colors_mean == pytest.approx(2.0)  # {W, U}
        assert summary.creatures_mean == pytest.approx(2.0)
        assert summary.type_creature_share == pytest.approx(2 / 3)
        assert summary.mana_value_hist == pytest.approx([1.0, 0.0, 1.0, 0.0, 1.0])

    def test_creature_is_the_type_not_printed_power_toughness(self, tmp_path):
        """A Vehicle prints power/toughness but is no creature; a 0/0 creature is one."""
        from sealed.application.train_picker._pools import _prepare_pools
        from sealed.application.train_picker._validation import _distrib_summaries
        from sealed.domain.deck import SealedPool
        from sealed.infrastructure.card_files import ConvertedCards

        letter_dir = tmp_path / "c"
        letter_dir.mkdir()
        cards = {
            "card_vehicle": ("artifact vehicle", "4", "4"),
            "card_zero_zero": ("creature", "0", "0"),
        }
        names = []
        for i in range(NONLAND_DECK_SIZE):
            name = f"card_filler{i:02d}"
            cards[name] = ("sorcery", None, None)
        for name, (types, power, toughness) in cards.items():
            text = f"name: {name}\ntypes: {types}\n"
            if power is not None:
                text += f"power toughness: {power}/{toughness}\n"
            (letter_dir / f"{name}.txt").write_text(text, encoding="utf-8")
            np.savez(
                letter_dir / f"{name}.npz",
                embedding=np.zeros(WIDTH, dtype=np.float32),
            )
            names.append(name)
        prepared = _prepare_pools(
            [SealedPool("SET", names)], ConvertedCards(tmp_path),
        )
        by_name = dict(zip(prepared[0].names, prepared[0].is_creature))
        assert by_name["card_vehicle"] is np.False_
        assert by_name["card_zero_zero"] is np.True_
        summary = _distrib_summaries(prepared, [[0, 1]])
        assert summary.creatures_mean == pytest.approx(1.0)
