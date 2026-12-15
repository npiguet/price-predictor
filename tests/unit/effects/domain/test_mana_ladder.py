"""The mana ladder: whether a player's pool changed, by how much in all, and
how the total divides among the colours, read back per colour under the
names the rule map uses (``mana_delta_g``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as functional

from effects.domain.effect_targets import derive_targets
from effects.domain.event_schema import Event, EventType
from effects.domain.field_kinds import FIELD_KINDS, FieldScoring
from effects.domain.field_types import FieldType
from effects.domain.head_decoding import HeadReading, decoder_of
from effects.domain.output_layout import (
    FIELD_SLICES,
    FIELDS_BY_NAME,
    GATE_INDEX,
    MANA_LADDER,
    MANA_READINGS,
    PER_ENTITY_WIDTH,
    FieldScope,
)
from effects.domain.records import ResolutionPayload
from effects.domain.rule_mask import RuleMask, copy_weights
from effects.domain.rule_output_targets import entity_indicators, reads_output
from tests.unit.effects.domain.effect_targets_support import Board, _on_board

SPLIT = FIELD_KINDS[FieldType.SPLIT]


def _targets(*events: Event):
    """A resolution's targets on a board holding players P0 and P1."""
    return derive_targets(_on_board(ResolutionPayload(events=events), Board()))


def _produced(player: str, **mana: int) -> Event:
    return Event(type=EventType.MANA_PRODUCED, subjects=(player,),
                 params={"mana_by_color": mana})


class TestTheSplit:
    def test_its_loss_is_each_unit_s_negative_log_share(self):
        logits = torch.tensor([[0.0, 1.0, -1.0, 2.0, 0.5, 0.0]])
        counts = torch.tensor([[0.0, 0.0, 0.0, 2.0, 1.0, 0.0]])
        log_shares = functional.log_softmax(logits, dim=-1)
        expected = -(2 * log_shares[0, 3] + log_shares[0, 4])
        assert float(SPLIT.terms(logits, counts, FieldScoring(6, None))[0]) == pytest.approx(
            float(expected))

    def test_its_best_constant_is_the_pooled_shares(self):
        """Three red units and one green over two records: 3/4 and 1/4,
        whichever record they came from."""
        counts = torch.tensor([[0.0, 0.0, 0.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        shares = torch.softmax(SPLIT.best_constant(counts, arity=6, cap=None), dim=-1)
        assert shares[3] == pytest.approx(0.75, abs=1e-5)
        assert shares[4] == pytest.approx(0.25, abs=1e-5)

    def test_its_best_constant_scores_below_any_other(self):
        counts = torch.tensor([[1.0, 0.0, 2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 1.0, 0.0, 0.0, 1.0]])
        best = SPLIT.best_constant(counts, arity=6, cap=None)
        scoring = FieldScoring(6, None)
        at_best = SPLIT.loss(best.expand(2, 6), counts, scoring)
        moved = best + torch.tensor([0.3, -0.2, 0.0, 0.1, 0.0, -0.1])
        assert float(at_best) < float(SPLIT.loss(moved.expand(2, 6), counts, scoring))

    def test_a_weighted_record_counts_as_repeated(self):
        counts = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        weighted = SPLIT.best_constant(counts, arity=6, cap=None, weights=torch.tensor([3.0, 1.0]))
        repeated = SPLIT.best_constant(counts[[0, 0, 0, 1]], arity=6, cap=None)
        assert torch.allclose(weighted, repeated)


class TestTheLayout:
    def test_the_ladder_is_three_player_fields_a_binary_a_signed_total_and_a_split(self):
        specs = [FIELDS_BY_NAME[name] for name in MANA_LADDER]
        assert [spec.type for spec in specs] == [
            FieldType.BINARY, FieldType.SIGNED_DELTA, FieldType.SPLIT]
        assert all(spec.scope is FieldScope.PLAYER for spec in specs)
        assert specs[2].width == len(MANA_READINGS) == 6

    def test_only_whether_the_pool_changed_takes_a_silent_value(self):
        """The total and the split train only where the pool changed."""
        assert [FIELDS_BY_NAME[name].silent for name in MANA_LADDER] == [0.0, None, None]

    def test_no_colour_has_a_field_of_its_own(self):
        assert not set(MANA_READINGS) & set(FIELDS_BY_NAME)
        assert all(reads_output(name) for name in MANA_READINGS)


def test_a_rule_naming_a_colour_trains_the_whole_ladder():
    """Under the hard mask, an added copy drawn for a rule whose map names
    ``mana_delta_g`` trains the three fields that reading is read off."""
    record = SimpleNamespace(curation=SimpleNamespace(
        drawn_rules=("605.1a",), is_added=True, rule_entities=("P0",),
        natural_share=1.0, copies=2))
    weights = copy_weights(record, RuleMask.HARD, {"605.1a": ("mana_delta_g",)})
    assert all(weights.weight(name) == 1.0 for name in MANA_LADDER)
    assert weights.weight("life_delta") == 0.0


class TestTheRuleTestIndicators:
    def test_a_colour_reads_its_own_amount(self):
        targets = _targets(_produced("P0", G=2, R=1))
        assert entity_indicators("mana_delta_g", targets, "P0") == [2.0]
        assert entity_indicators("mana_delta_r", targets, "P0") == [1.0]
        assert entity_indicators("mana_delta_u", targets, "P0") == [0.0]

    def test_a_drained_colour_reads_negative(self):
        targets = _targets(Event(type=EventType.MANA_LOST, subjects=("P1",),
                                 params={"mana_by_color": {"U": 2}}))
        assert entity_indicators("mana_delta_u", targets, "P1") == [-2.0]

    def test_an_affected_player_whose_pool_did_not_change_reads_zero(self):
        targets = _targets(Event(type=EventType.LIFE_CHANGE, subjects=("P0",),
                                 params={"delta": -3}))
        assert entity_indicators("mana_delta_g", targets, "P0") == [0.0]


def test_a_colour_s_reading_is_the_ladder_s_product():
    """P(affected) × P(changed) × the expected signed total × the colour's share."""
    generator = torch.Generator().manual_seed(3)
    gathered = torch.randn(2, 1, PER_ENTITY_WIDTH, generator=generator)
    heads = SimpleNamespace(gathered=gathered)
    rows, columns = torch.tensor([0, 1]), torch.tensor([0, 0])
    read = decoder_of("mana_delta_b").candidates(heads, rows, columns)

    outputs = gathered[rows, columns]
    changed = torch.sigmoid(outputs[:, FIELD_SLICES["mana_changed"][0]])
    total = HeadReading(outputs).expected("mana_delta", conditional=True)
    start, end = FIELD_SLICES["mana_split"]
    share = torch.softmax(outputs[:, start:end], dim=-1)[:, MANA_READINGS["mana_delta_b"]]
    affected = torch.sigmoid(outputs[:, GATE_INDEX])
    assert torch.allclose(read, (affected * changed * total * share).unsqueeze(-1))
    conditional = decoder_of("mana_delta_b").conditional_candidates(heads, rows, columns)
    assert torch.allclose(conditional, (changed * total * share).unsqueeze(-1))
