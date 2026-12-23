"""DraftAgentModel architecture + forward shapes (FR-023 … FR-028, SC-006)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from draft.domain.agent_model import (
    DraftAgentArchitectureError,
    DraftAgentConfig,
    DraftAgentModel,
    PickBatch,
)
from draft.domain.pick_state import NUM_TYPES


def test_default_d_model_is_concat_width_no_projection() -> None:
    cfg = DraftAgentConfig(embedding_dim=40, packs=3, P=15)
    assert cfg.d_model == 40 + NUM_TYPES + cfg.d_packs_ago + cfg.d_pick_ago
    model = DraftAgentModel(cfg)
    assert isinstance(model.input_projection, torch.nn.Identity)


def test_non_default_d_model_inserts_linear() -> None:
    cfg = DraftAgentConfig(embedding_dim=40, packs=3, P=15, d_model=64)
    model = DraftAgentModel(cfg)
    assert isinstance(model.input_projection, torch.nn.Linear)
    assert model.input_projection.in_features == cfg.concat_width
    assert model.input_projection.out_features == 64


def test_indivisible_heads_raises_fast() -> None:
    with pytest.raises(DraftAgentArchitectureError):
        DraftAgentConfig(embedding_dim=40, packs=3, P=15, d_model=64, n_heads=7)


def _batch(cfg: DraftAgentConfig, b: int, n: int) -> PickBatch:
    """A random batch of ``b`` states of ``n`` cards each."""
    return PickBatch(
        card_emb=torch.randn(b, n, cfg.embedding_dim),
        type_idx=torch.randint(0, NUM_TYPES, (b, n)),
        packs_ago=torch.randint(0, 3, (b, n)),
        pick_ago=torch.randint(0, cfg.P, (b, n)),
        card_mask=torch.ones(b, n, dtype=torch.bool),
        pack_number=torch.randint(1, cfg.packs + 1, (b,)),
        pick_number=torch.randint(1, cfg.P + 1, (b,)),
    )


def test_forward_head_shapes() -> None:
    cfg = DraftAgentConfig(embedding_dim=40, packs=3, P=15)
    model = DraftAgentModel(cfg).eval()
    with torch.no_grad():
        logits, critic = model(_batch(cfg, b=4, n=10))
    assert logits.shape == (4, 10)  # one policy logit per card token
    assert critic.shape == (4,)     # one critic scalar per example (CONTEXT token)


def test_padding_does_not_change_real_token_outputs() -> None:
    """Masked padding must not leak into the real tokens' representations."""
    cfg = DraftAgentConfig(embedding_dim=16, packs=3, P=15)
    model = DraftAgentModel(cfg)
    model.eval()
    torch.manual_seed(1)
    n, pad = 6, 3
    batch = _batch(cfg, 1, n)
    # The same cards, then padding tokens with garbage features, masked out.
    garbage = _batch(cfg, 1, pad)
    per_token = ("card_emb", "type_idx", "packs_ago", "pick_ago")
    padded = replace(
        batch,
        card_mask=torch.cat([batch.card_mask, torch.zeros(1, pad, dtype=torch.bool)], dim=1),
        **{name: torch.cat([getattr(batch, name), getattr(garbage, name)], dim=1)
           for name in per_token},
    )
    with torch.no_grad():
        logits_a, critic_a = model(batch)
        logits_b, critic_b = model(padded)

    assert torch.allclose(logits_a, logits_b[:, :n], atol=1e-5)
    assert torch.allclose(critic_a, critic_b, atol=1e-5)


def _reference_trunk(model: DraftAgentModel, batch: PickBatch):
    """The trunk as ``forward`` computed it before ``forward_features`` existed,
    and as the draft probes re-ran it."""
    import torch.nn.functional as F

    type_onehot = F.one_hot(batch.type_idx, NUM_TYPES).to(batch.card_emb.dtype)
    card_feat = torch.cat([batch.card_emb, type_onehot, model.packs_ago_embed(batch.packs_ago),
                           model.pick_ago_embed(batch.pick_ago)], dim=-1)
    x = model.input_projection(card_feat)
    ctx = (model.pack_number_embed(batch.pack_number)
           + model.pick_number_embed(batch.pick_number)).unsqueeze(1)
    x = torch.cat([ctx, x], dim=1)
    ctx_real = torch.zeros(x.size(0), 1, dtype=torch.bool, device=x.device)
    pad = torch.cat([ctx_real, ~batch.card_mask], dim=1)
    for sab in model.sab_layers:
        x = sab(x, attn_padding_mask=pad)
    return x


@pytest.mark.parametrize("d_model", [None, 32])
def test_forward_features_is_the_trunk_forward_reads_its_heads_off(d_model) -> None:
    """Same tensors, bit for bit, with and without the input projection, on a
    padded batch."""
    torch.manual_seed(1)
    cfg = DraftAgentConfig(embedding_dim=12, packs=3, P=5, d_model=d_model,
                           n_layers=2, n_heads=4)
    model = DraftAgentModel(cfg).to("cpu").eval()
    batch = _batch(cfg, 3, 7)
    batch.card_mask[0, 5:] = False
    with torch.no_grad():
        features = model.forward_features(batch)
        logits, critic = model(batch)
        reference = _reference_trunk(model, batch)
    assert torch.equal(features, reference)
    assert torch.equal(critic, model.critic_head(reference[:, 0, :]).squeeze(-1))
    assert torch.equal(logits, model.policy_head(reference[:, 1:, :]).squeeze(-1))
