"""The relation-size probe's per-layer measures."""

from __future__ import annotations

import torch
from effect_knowledge_probes.relation_size import measure

from effects.domain.relation_attention import RelationEncoderLayer, RelationLayerConfig


def _layer_and_inputs():
    torch.manual_seed(0)
    layer = RelationEncoderLayer(RelationLayerConfig(16, 2, 32, 0.0, relation_types=3)).eval()
    x = torch.randn(2, 5, 16)
    padding = torch.tensor([[False] * 5, [False, False, False, False, True]])
    # (batch, slot i, slot j, type): slot 0 linked to 1 and 2, slot 3 to 0.
    relations = torch.tensor([[0, 0, 1, 0], [0, 0, 2, 1], [1, 3, 0, 2]])
    return layer, x, padding, relations


def test_zero_tables_add_nothing():
    layer, x, padding, relations = _layer_and_inputs()
    found = measure(layer, x, padding, relations)
    assert found["bonus"] == 0.0
    assert found["value share"] == 0.0
    assert found["weight on linked pairs"] == found["weight on linked pairs, relations off"]


def test_a_key_aligned_with_the_queries_raises_the_weight_on_linked_pairs():
    layer, x, padding, relations = _layer_and_inputs()
    with torch.no_grad():
        q = torch.nn.functional.linear(layer.norm1(x), layer.self_attn.in_proj_weight[:16],
                                       layer.self_attn.in_proj_bias[:16])
        direction = q.view(2, 5, 2, 8).mean((0, 1))  # (heads, d)
        layer.rel_k.copy_(10 * direction[:, None, :].expand_as(layer.rel_k))
    found = measure(layer, x, padding, relations)
    assert found["bonus"] > 0
    assert found["weight on linked pairs"] > found["weight on linked pairs, relations off"]
