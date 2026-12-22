"""Unit tests for the picker losses, the KL penalty and the masked policy entropy."""

from __future__ import annotations

import pytest
import torch

from price_predictor.infrastructure.torch_training import kl_divergence, policy_entropy
from sealed.application.train_picker._losses import LossInputs, LossSpec, _compute_losses

# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #

def _default_losses(picker_rewards: torch.Tensor):
    """The losses at entropy 0.01, pool-quality 0.1 for ``(B, S)`` rewards, with
    zero log-probs and pool-quality predictions that take gradients."""
    n_pools, n_samples = picker_rewards.shape
    return _compute_losses(
        LossInputs(
            picker_rewards,
            torch.zeros(n_pools, n_samples, requires_grad=True),
            torch.ones(n_pools),
            torch.zeros(n_pools, requires_grad=True),
        ),
        LossSpec(0.01, 0.1),
    )


class TestLosses:
    def test_baseline_is_per_pool_mean(self):
        losses = _default_losses(torch.tensor([[1.0, 3.0], [10.0, 0.0]]))
        assert losses.baseline.tolist() == pytest.approx([2.0, 5.0])

    def test_advantage_detached(self):
        losses = _default_losses(torch.tensor([[1.0, 3.0]]))
        assert not losses.advantage.requires_grad

    def test_zero_advantage_zero_picker_loss_gradient(self):
        # All sampled decks score equally -> advantage all zero -> no picker-loss gradient.
        picker_rewards = torch.full((1, 4), 5.0)
        log_prob = torch.randn(1, 4, requires_grad=True)
        entropy = torch.ones(1)
        pool_quality_pred = torch.zeros(1, requires_grad=True)
        losses = _compute_losses(
            LossInputs(picker_rewards, log_prob, entropy, pool_quality_pred),
            LossSpec(0.0, 0.0),
        )
        losses.picker_loss.backward()
        assert torch.allclose(log_prob.grad, torch.zeros_like(log_prob.grad))

    def test_aux_target_is_detached_baseline(self):
        picker_rewards = torch.tensor([[2.0, 4.0]], requires_grad=True)
        log_prob = torch.zeros(1, 2)
        entropy = torch.ones(1)
        pool_quality_pred = torch.zeros(1, requires_grad=True)
        losses = _compute_losses(
            LossInputs(picker_rewards, log_prob, entropy, pool_quality_pred),
            LossSpec(0.0, 1.0),
        )
        losses.pool_quality_loss.backward()
        # Gradient flows to pool_quality_pred, not back into picker_rewards (target detached).
        assert pool_quality_pred.grad is not None
        assert picker_rewards.grad is None

    def test_normalize_advantage_unit_variance_per_pool(self):
        # GRPO normalization: each pool's advantage is zero-mean, unit-std
        # (population), independent of that pool's raw reward spread.
        picker_rewards = torch.tensor([[1.0, 3.0], [100.0, 0.0]])
        log_prob = torch.zeros(2, 2)
        losses = _compute_losses(
            LossInputs(picker_rewards, log_prob, torch.ones(2), torch.zeros(2)),
            LossSpec(0.0, 0.0, normalize_advantage=True),
        )
        adv = losses.advantage
        assert torch.allclose(adv.mean(dim=1), torch.zeros(2), atol=1e-5)
        assert torch.allclose(adv.std(dim=1, unbiased=False), torch.ones(2), atol=1e-3)
        # The pool-quality/baseline target stays the raw per-pool mean (unnormalized).
        assert losses.baseline.tolist() == pytest.approx([2.0, 50.0])

    def test_normalize_advantage_degenerate_pool_no_nan(self):
        # All samples equal -> std 0; the eps floor keeps the advantage finite
        # (and ~0, since the numerator is 0) rather than NaN/inf.
        picker_rewards = torch.full((1, 4), 5.0)
        losses = _compute_losses(
            LossInputs(picker_rewards, torch.zeros(1, 4), torch.ones(1), torch.zeros(1)),
            LossSpec(0.0, 0.0, normalize_advantage=True),
        )
        assert torch.isfinite(losses.advantage).all()
        assert torch.allclose(losses.advantage, torch.zeros_like(losses.advantage))

    def test_topk_objective_maximizes_selected_log_probs(self):
        # topk keeps the k highest-reward decks per pool and maximizes their
        # log-prob (max-likelihood), independent of any advantage/baseline.
        picker_rewards = torch.tensor([[1.0, 9.0, 2.0, 8.0]])  # top-2 are idx 1, 3
        log_prob = torch.tensor([[-5.0, -1.0, -4.0, -2.0]])
        losses = _compute_losses(
            LossInputs(picker_rewards, log_prob, torch.ones(1), torch.zeros(1)),
            LossSpec(0.0, 0.0, objective="topk", topk=2),
        )
        # picker_loss = -mean(log_prob[selected]) = -mean([-1.0, -2.0]) = 1.5
        assert losses.picker_loss.item() == pytest.approx(1.5)

    def test_topk_objective_ignores_advantage_magnitude(self):
        # Scale-invariance: scaling the picker_rewards (without changing their order)
        # leaves the topk picker loss unchanged (only the ranking matters).
        log_prob = torch.tensor([[-5.0, -1.0, -4.0, -2.0]])
        base = torch.tensor([[1.0, 9.0, 2.0, 8.0]])
        a = _compute_losses(
            LossInputs(base, log_prob, torch.ones(1), torch.zeros(1)),
            LossSpec(0.0, 0.0, objective="topk", topk=2),
        )
        b = _compute_losses(
            LossInputs(base * 1000.0, log_prob, torch.ones(1), torch.zeros(1)),
            LossSpec(0.0, 0.0, objective="topk", topk=2),
        )
        assert a.picker_loss.item() == pytest.approx(b.picker_loss.item())

    def test_topk_clamps_to_n_samples(self):
        # k larger than the sample count keeps all samples without error.
        picker_rewards = torch.tensor([[1.0, 2.0, 3.0]])
        log_prob = torch.tensor([[-1.0, -2.0, -3.0]])
        losses = _compute_losses(
            LossInputs(picker_rewards, log_prob, torch.ones(1), torch.zeros(1)),
            LossSpec(0.0, 0.0, objective="topk", topk=99),
        )
        # All three kept: -mean([-1, -2, -3]) = 2.0
        assert losses.picker_loss.item() == pytest.approx(2.0)

    def test_topk_entropy_and_aux_match_reinforce(self):
        # Only the picker loss differs between objectives; entropy and pool-quality are
        # computed identically.
        picker_rewards = torch.tensor([[1.0, 9.0, 2.0, 8.0]])
        log_prob = torch.randn(1, 4)
        entropy = torch.tensor([2.5])
        pool_quality_pred = torch.tensor([3.0])
        rein = _compute_losses(
            LossInputs(picker_rewards, log_prob, entropy, pool_quality_pred),
            LossSpec(0.01, 0.1, objective="reinforce"),
        )
        topk = _compute_losses(
            LossInputs(picker_rewards, log_prob, entropy, pool_quality_pred),
            LossSpec(0.01, 0.1, objective="topk", topk=2),
        )
        assert topk.entropy_loss.item() == pytest.approx(rein.entropy_loss.item())
        assert topk.pool_quality_loss.item() == pytest.approx(rein.pool_quality_loss.item())


class TestKL:
    def test_zero_when_identical(self):
        logits = torch.randn(2, 6)
        pool_mask = torch.ones(2, 6, dtype=torch.bool)
        kl = kl_divergence(logits, logits.clone(), pool_mask).mean()
        assert kl.item() == pytest.approx(0.0, abs=1e-6)

    def test_positive_when_different(self):
        a = torch.tensor([[3.0, 0.0, 0.0]])
        b = torch.tensor([[0.0, 0.0, 3.0]])
        pool_mask = torch.ones(1, 3, dtype=torch.bool)
        assert kl_divergence(a, b, pool_mask).mean().item() > 0.0

    def test_gradient_finite_with_padding(self):
        # Masked positions make logp - logq = -inf - -inf = nan; the backward
        # must not propagate that nan into the logit gradient.
        logits = torch.randn(2, 6, requires_grad=True)
        ref = torch.randn(2, 6)
        pool_mask = torch.tensor(
            [[True, True, True, False, False, False],
             [True, True, True, True, False, False]],
        )
        kl_divergence(logits, ref, pool_mask).mean().backward()
        assert torch.isfinite(logits.grad).all()


class TestEntropyMasking:
    def test_padding_excluded(self):
        logits = torch.tensor([[1.0, 2.0, 100.0]])
        full = torch.ones(1, 3, dtype=torch.bool)
        masked = torch.tensor([[True, True, False]])
        ent_full = policy_entropy(logits, full)
        ent_masked = policy_entropy(logits, masked)
        # Dropping the high-logit padded position changes the entropy and keeps
        # it finite (no nan from -inf * 0).
        assert torch.isfinite(ent_masked).all()
        assert ent_masked.item() != ent_full.item()

    def test_gradient_finite_with_padding(self):
        # Regression guard: masked positions have logp = -inf, p = 0, so the
        # entropy product is 0 * -inf = nan. The forward value is masked clean,
        # but autograd would otherwise backpropagate nan into every parameter
        # (which NaN-poisoned the picker on its first optimizer step).
        logits = torch.randn(2, 6, requires_grad=True)
        pool_mask = torch.tensor(
            [[True, True, True, False, False, False],
             [True, True, True, True, False, False]],
        )
        policy_entropy(logits, pool_mask).sum().backward()
        assert torch.isfinite(logits.grad).all()
