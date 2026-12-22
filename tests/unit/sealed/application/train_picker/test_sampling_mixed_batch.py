"""A batch of pools of different sizes: a finished row's idle steps never put a
non-finite value into the Plackett-Luce log-probability (and so into the loss)."""

from __future__ import annotations

import torch

from sealed.application.train_picker._sampling import (
    SampledDecks,
    SamplingSpec,
    _sample_decks,
    _sampled_log_prob,
)
from sealed.domain.deck_search import NONLAND_DECK_SIZE


def _batch(spells_in_small_pool: int, lands_in_big_pool: int):
    """Two pools padded to one width: a small pool of nonland cards only, a big one of
    ``NONLAND_DECK_SIZE`` nonland cards and many lands that needs more sampling steps."""
    big_n = NONLAND_DECK_SIZE + lands_in_big_pool
    pool_mask = torch.zeros(2, big_n, dtype=torch.bool)
    pool_mask[0, :spells_in_small_pool] = True
    pool_mask[1, :] = True
    is_land = torch.zeros(2, big_n, dtype=torch.bool)
    is_land[1, NONLAND_DECK_SIZE:] = True
    torch.manual_seed(0)
    logits = torch.randn(2, big_n, requires_grad=True)
    return logits, is_land, pool_mask


def _log_prob(logits, is_land, pool_mask):
    spec = SamplingSpec(n_samples=4, temperature=1.0)
    picks, mask = _sample_decks(logits.detach(), is_land, pool_mask, spec)
    decks = SampledDecks(picks, mask, spec.n_samples)
    return _sampled_log_prob(logits, pool_mask, decks, spec.temperature)


def test_a_pool_whose_every_card_is_picked_before_a_batch_mate_finishes_stays_finite():
    logits, is_land, pool_mask = _batch(NONLAND_DECK_SIZE, lands_in_big_pool=12)
    log_prob = _log_prob(logits, is_land, pool_mask)
    assert torch.isfinite(log_prob).all()
    log_prob.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_a_pool_under_the_nonland_quota_stays_finite():
    logits, is_land, pool_mask = _batch(NONLAND_DECK_SIZE - 3, lands_in_big_pool=12)
    pool_mask[0, NONLAND_DECK_SIZE - 3:] = False
    log_prob = _log_prob(logits, is_land, pool_mask)
    assert torch.isfinite(log_prob).all()
