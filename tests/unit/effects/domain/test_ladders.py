"""The ladders: whether an amount changed, by how much in all, and how the
total divides among its classes, read back per class under the names the
rule map uses (``mana_delta_g``, ``counters_delta_p1p1``)."""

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
    AFFECTED_INDEX,
    COUNTER_LADDER,
    FIELD_SLICES,
    FIELDS_BY_NAME,
    LADDERS,
    MANA_LADDER,
    OTHER_COUNTER,
    PER_ENTITY_WIDTH,
    READINGS,
    FieldScope,
    counter_reading,
)
from effects.domain.records import ResolutionPayload
from effects.domain.rule_mask import RuleMask, copy_weights
from effects.domain.rule_output_targets import entity_indicators, reads_output
from tests.unit.effects.domain.effect_targets_support import Board, _entity, _on_board

SPLIT = FIELD_KINDS[FieldType.SPLIT]


def _targets(*events: Event):
    """A resolution's targets on a board holding players P0 and P1 and
    permanent E1."""
    return derive_targets(_on_board(ResolutionPayload(events=events), Board.of(_entity("E1"))))


def _produced(player: str, **mana: int) -> Event:
    return Event(type=EventType.MANA_PRODUCED, subjects=(player,),
                 params={"mana_by_color": mana})


def _counters(counter_type: str, delta: int, subject: str = "E1") -> Event:
    return Event(type=EventType.COUNTER_CHANGE, subjects=(subject,),
                 params={"counter_type": counter_type, "delta": delta})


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


@pytest.mark.parametrize(("ladder", "scope"), [
    (MANA_LADDER, FieldScope.PLAYER), (COUNTER_LADDER, FieldScope.PERMANENT)])
class TestTheLayout:
    def test_a_ladder_is_a_binary_a_signed_total_and_a_split(self, ladder, scope):
        specs = [FIELDS_BY_NAME[name] for name in ladder.fields]
        assert [spec.type for spec in specs] == [
            FieldType.BINARY, FieldType.SIGNED_DELTA, FieldType.SPLIT]
        assert all(spec.scope is scope for spec in specs)
        assert specs[2].width == len(ladder.classes) == len(ladder.readings())

    def test_only_whether_it_changed_takes_a_silent_value(self, ladder, scope):
        """The total and the split train only where the amount changed."""
        assert [FIELDS_BY_NAME[name].silent for name in ladder.fields] == [0.0, None, None]

    def test_no_class_has_a_field_of_its_own(self, ladder, scope):
        assert not set(ladder.readings()) & set(FIELDS_BY_NAME)
        assert all(reads_output(name) for name in ladder.readings())


def test_every_reading_names_one_ladder_class():
    assert len(READINGS) == sum(len(ladder.classes) for ladder in LADDERS)
    p1p1 = COUNTER_LADDER.classes.index("P1P1")
    assert READINGS[counter_reading("P1P1")] == (COUNTER_LADDER, p1p1)
    assert READINGS["counters_delta_other"][1] == COUNTER_LADDER.classes.index(OTHER_COUNTER)


@pytest.mark.parametrize(("reading", "ladder"), [
    ("mana_delta_g", MANA_LADDER), ("counters_delta_p1p1", COUNTER_LADDER)])
def test_a_rule_naming_a_class_trains_the_whole_ladder(reading, ladder):
    """Under the hard mask, an added copy drawn for a rule whose map names a
    reading trains the three fields that reading is read off."""
    record = SimpleNamespace(curation=SimpleNamespace(
        drawn_rules=("605.1a",), is_added=True, rule_entities=("P0",),
        natural_share=1.0, copies=2))
    weights = copy_weights(record, RuleMask.HARD, {"605.1a": (reading,)})
    assert all(weights.weight(name) == 1.0 for name in ladder.fields)
    assert weights.weight("life_delta") == 0.0


class TestTheTargets:
    def test_counters_train_the_ladder_whether_how_much_and_which_types(self):
        fields = _targets(_counters("P1P1", 2), _counters("CHARGE", 1))["E1"].fields
        assert (fields["counters_changed"], fields["counters_delta"]) == (1.0, 3.0)
        split = fields["counters_split"]
        assert split[COUNTER_LADDER.classes.index("P1P1")] == 2.0
        assert split[COUNTER_LADDER.classes.index("CHARGE")] == 1.0
        assert sum(split) == 3.0

    def test_an_unlisted_counter_type_is_split_as_other(self):
        fields = _targets(_counters("FLYING", 1))["E1"].fields
        assert fields["counters_split"][COUNTER_LADDER.classes.index(OTHER_COUNTER)] == 1.0

    def test_counters_meeting_their_opposite_leave_the_split_unknown(self):
        """−1/−1 counters arriving where +1/+1 counters were (rule 704.5q)."""
        entry = _targets(_counters("M1M1", 3), _counters("P1P1", -1))["E1"]
        assert (entry.fields["counters_changed"], entry.fields["counters_delta"]) == (1.0, 2.0)
        assert "counters_split" in entry.unknown

    def test_counters_that_net_to_nothing_write_no_ladder(self):
        entry = _targets(_counters("P1P1", 1), _counters("P1P1", -1))["E1"]
        assert not {"counters_changed", "counters_delta", "counters_split"} & set(entry.fields)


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

    def test_a_counter_type_reads_its_own_signed_amount(self):
        targets = _targets(_counters("P1P1", -2))
        assert entity_indicators("counters_delta_p1p1", targets, "E1") == [-2.0]
        assert entity_indicators("counters_delta_charge", targets, "E1") == [0.0]


@pytest.mark.parametrize(("reading", "ladder"), [
    ("mana_delta_b", MANA_LADDER), ("counters_delta_m1m1", COUNTER_LADDER)])
def test_a_class_s_reading_is_the_ladder_s_product(reading, ladder):
    """P(affected) × P(changed) × the expected signed total × the class's share."""
    generator = torch.Generator().manual_seed(3)
    gathered = torch.randn(2, 1, PER_ENTITY_WIDTH, generator=generator)
    heads = SimpleNamespace(gathered=gathered)
    rows, columns = torch.tensor([0, 1]), torch.tensor([0, 0])
    read = decoder_of(reading).candidates(heads, rows, columns)

    outputs = gathered[rows, columns]
    changed = torch.sigmoid(outputs[:, FIELD_SLICES[ladder.changed][0]])
    total = HeadReading(outputs).expected(ladder.total, conditional=True)
    start, end = FIELD_SLICES[ladder.split]
    share = torch.softmax(outputs[:, start:end], dim=-1)[:, READINGS[reading][1]]
    affected = torch.sigmoid(outputs[:, AFFECTED_INDEX])
    assert torch.allclose(read, (affected * changed * total * share).unsqueeze(-1))
    conditional = decoder_of(reading).conditional_candidates(heads, rows, columns)
    assert torch.allclose(conditional, (changed * total * share).unsqueeze(-1))
