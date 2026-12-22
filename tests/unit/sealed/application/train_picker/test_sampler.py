"""Unit tests for the deck picker's sampler and its Plackett-Luce log-probability."""

from __future__ import annotations

import pytest
import torch

from sealed.application.train_picker._sampling import (
    SamplingSpec,
    _plackett_luce_log_prob,
    _sample_decks,
)
from sealed.domain.deck_search import NONLAND_DECK_SIZE

# --------------------------------------------------------------------------- #
# Sampler
# --------------------------------------------------------------------------- #

def _pool(n_nonlands: int, n_lands: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = n_nonlands + n_lands
    is_land = torch.zeros(1, n, dtype=torch.bool)
    is_land[0, n_nonlands:] = True
    pool_mask = torch.ones(1, n, dtype=torch.bool)
    return is_land, pool_mask


class TestSampler:
    def test_stops_at_nonland_quota(self):
        torch.manual_seed(0)
        is_land, pool_mask = _pool(n_nonlands=30, n_lands=4)
        logits = torch.randn(1, 34)
        picks, mask = _sample_decks(
            logits, is_land, pool_mask, SamplingSpec(n_samples=8, temperature=1.0),
        )
        assert picks.shape[0] == 8
        assert picks.shape == mask.shape
        for row in range(8):
            real_idx = picks[row][mask[row]]
            land_flags = is_land[0][real_idx]
            n_nonlands = int((~land_flags).sum())
            assert n_nonlands == NONLAND_DECK_SIZE

    def test_no_card_picked_twice(self):
        torch.manual_seed(1)
        is_land, pool_mask = _pool(n_nonlands=30, n_lands=5)
        logits = torch.randn(1, 35)
        picks, mask = _sample_decks(
            logits, is_land, pool_mask, SamplingSpec(n_samples=16, temperature=1.0),
        )
        for row in range(16):
            real_idx = picks[row][mask[row]].tolist()
            assert len(real_idx) == len(set(real_idx))

    def test_lands_bucketed_not_counted(self):
        # Lands have the highest logits so they're picked early but don't count
        # toward the nonland quota; the walk still ends with exactly 23 nonland cards.
        is_land, pool_mask = _pool(n_nonlands=25, n_lands=3)
        logits = torch.zeros(1, 28)
        logits[0, 25:] = 10.0  # lands ranked highest
        picks, mask = _sample_decks(
            logits, is_land, pool_mask, SamplingSpec(n_samples=4, temperature=0.5),
        )
        for row in range(4):
            real_idx = picks[row][mask[row]]
            land_flags = is_land[0][real_idx]
            assert int((~land_flags).sum()) == NONLAND_DECK_SIZE
            assert int(land_flags.sum()) == 3  # all 3 lands taken early

    def test_batched_across_b_and_s(self):
        torch.manual_seed(2)
        is_land = torch.zeros(3, 30, dtype=torch.bool)
        is_land[:, 25:] = True
        pool_mask = torch.ones(3, 30, dtype=torch.bool)
        logits = torch.randn(3, 30)
        picks, mask = _sample_decks(
            logits, is_land, pool_mask, SamplingSpec(n_samples=5, temperature=1.0),
        )
        assert picks.shape[0] == 3 * 5


# --------------------------------------------------------------------------- #
# Plackett-Luce log-prob
# --------------------------------------------------------------------------- #

class TestPlackettLuce:
    def test_matches_hand_computation(self):
        logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
        picks = torch.tensor([[0, 2]])
        picked_mask = torch.tensor([[True, True]])
        lp = _plackett_luce_log_prob(logits, picks, picked_mask)

        step0 = 2.0 - torch.logsumexp(torch.tensor([2.0, 1.0, 0.5, -1.0]), 0)
        step1 = 0.5 - torch.logsumexp(torch.tensor([1.0, 0.5, -1.0]), 0)
        expected = step0 + step1
        assert lp.item() == pytest.approx(expected.item(), abs=1e-5)

    def test_masked_steps_ignored(self):
        logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
        picks = torch.tensor([[0, 2, 1]])
        # The third step is a discarded pick; it must contribute 0.
        mask_full = torch.tensor([[True, True, True]])
        mask_short = torch.tensor([[True, True, False]])
        lp_short = _plackett_luce_log_prob(logits.clone(), picks.clone(), mask_short)
        # Recompute with only the first two real picks.
        lp_two = _plackett_luce_log_prob(
            logits.clone(), picks[:, :2].clone(), mask_full[:, :2],
        )
        assert lp_short.item() == pytest.approx(lp_two.item(), abs=1e-5)

    def test_differentiable_in_logits(self):
        logits = torch.tensor([[2.0, 1.0, 0.5, -1.0]], requires_grad=True)
        picks = torch.tensor([[0, 2]])
        mask = torch.tensor([[True, True]])
        lp = _plackett_luce_log_prob(logits, picks, mask)
        lp.sum().backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
