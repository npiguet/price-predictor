"""The relation ablation: zeroing a family's table rows, and its report tables."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from effect_knowledge_probes import relation_ablation

from effects.application.control_score import ControlScore, StratumScore
from effects.domain.relation_attention import RelationEncoderLayer, RelationLayerConfig
from effects.domain.relation_types import FAMILIES, RELATION_TYPES


def test_every_relation_type_belongs_to_exactly_one_family():
    rows = relation_ablation.family_types(FAMILIES)
    every = sorted(r for family in rows.values() for r in family)
    assert every == list(range(len(RELATION_TYPES)))
    assert len(rows["targets"]) == 8
    assert all(len(rows[family]) == 2 for family in FAMILIES if family != "targets")


def _layer_and_links():
    torch.manual_seed(0)
    layer = RelationEncoderLayer(
        RelationLayerConfig(16, 2, 32, 0.0, relation_types=len(RELATION_TYPES))).eval()
    with torch.no_grad():
        layer.rel_k.normal_()
        layer.rel_v.normal_()
    rows = relation_ablation.family_types(["attached_to", "blocks"])
    # (batch, from slot, to slot, type): two attachment links, one block, one target.
    links = torch.tensor([[0, 1, 2, rows["attached_to"][0]], [0, 3, 1, rows["attached_to"][1]],
                          [0, 2, 3, rows["blocks"][0]], [0, 0, 1, 20]])
    return layer, links, rows


def test_zeroing_a_family_s_rows_is_removing_its_links():
    layer, links, rows = _layer_and_links()
    x = torch.randn(1, 4, 16)
    kept = links[~torch.isin(links[:, 3], torch.tensor(rows["attached_to"]))]
    with torch.no_grad():
        without_links = layer(x, relations=kept)
        with relation_ablation.zeroed(layer, rows["attached_to"]):
            zeroed = layer(x, relations=links)
        as_trained = layer(x, relations=links)
    assert torch.allclose(zeroed, without_links, atol=1e-6)
    assert not torch.allclose(as_trained, without_links, atol=1e-3)


def test_the_tables_are_restored_after_a_variant_even_on_an_error():
    layer, _links, rows = _layer_and_links()
    keys, values = layer.rel_k.detach().clone(), layer.rel_v.detach().clone()
    with pytest.raises(RuntimeError):
        with relation_ablation.zeroed(layer, rows["blocks"]):
            assert layer.rel_k[:, rows["blocks"]].abs().sum() == 0
            raise RuntimeError
    assert torch.equal(layer.rel_k, keys) and torch.equal(layer.rel_v, values)


def _score(grid: float, rule: float) -> ControlScore:
    def stratum(shift: float) -> StratumScore:
        return StratumScore(
            components={"probes": 0.9, "grids": grid + shift, "rule_tests": rule,
                        "deviance": 0.5},
            items={"grids": {"combat": grid + shift}, "rule_tests": {"510.2": rule},
                   "probes": {"fires": 0.9}, "deviance": {"affected": 0.5}})
    return ControlScore({"card-disjoint": stratum(0.0), "game-disjoint": stratum(0.02)}, 0.5)


def test_the_report_tables_compare_each_variant_with_the_model_as_trained():
    rows = [*relation_ablation.item_rows(relation_ablation.AS_TRAINED, _score(0.8, 0.5)),
            *relation_ablation.item_rows("blocks", _score(0.6, 0.5))]
    table = pd.DataFrame(rows)
    summary = relation_ablation.summary_table(table).set_index("variant")
    assert summary.loc["blocks", "change in mean score"] == pytest.approx(-0.05)
    assert summary.loc[relation_ablation.AS_TRAINED, "change in mean score"] == 0
    moved = relation_ablation.moved_items(table, top=1)
    assert moved.iloc[0][["component", "item"]].tolist() == ["grids", "combat"]
    assert moved.iloc[0]["change"] == pytest.approx(-0.2)


def test_the_links_are_counted_in_the_scorer_s_packed_batches():
    from types import SimpleNamespace

    from effects.application.host_cache import pack

    relations = torch.tensor([[0, 1, 2, 8], [0, 2, 1, 9], [1, 0, 3, 8]])
    batch = pack(SimpleNamespace(inputs=SimpleNamespace(relations=relations)), rows=2)
    scorer = SimpleNamespace(strata={"card-disjoint": SimpleNamespace(
        chunks=[SimpleNamespace(batch=batch)])})
    assert relation_ablation.linked_types(scorer) == {8: 2, 9: 1}
