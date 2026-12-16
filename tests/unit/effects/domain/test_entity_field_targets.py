"""Where the per-entity head's affected output and fields train.

Root spec section 11.4: the legality outputs train on every entity they name,
whether or not they were affected, and a playability record does not train
the affected output.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
from torch.nn import functional

from effects.domain.effect_losses import EntityLossScoring, per_entity_loss
from effects.domain.effect_targets import derive_targets
from effects.domain.input_layout import Slot, SlotKind
from effects.domain.output_layout import (
    AFFECTED_INDEX,
    FIELD_SLICES,
    FIELDS_BY_NAME,
    PER_ENTITY_FIELDS,
    PER_ENTITY_WIDTH,
)
from effects.domain.surface_collation import entity_target_tensors
from tests.unit.effects.batch_builders import fields_everywhere, make_entity_targets

_RUN = "3550376f-3c30-4231-90cd-cc0f1b308e87"
_SHREDDERS_TECHNIQUE = f"{_RUN}.5-mwqw5tpydi06.4292"


@functools.cache
def _fixture() -> dict:
    from effects.infrastructure.shard_io import read_shard
    from tests.unit.effects.builders import GEN3_RECORDS

    return {record.record_id: record for record in read_shard(GEN3_RECORDS)}


@dataclass
class _Surface:
    slots: tuple
    entity_slots: tuple


def _surface_of(record) -> _Surface:
    """One slot per player and per card, in snapshot order."""
    slots = [Slot(SlotKind.GLOBAL, 0), Slot(SlotKind.ACT, 1)]
    for player in record.state.players:
        slots.append(Slot(SlotKind.PLAYER, len(slots), player_id=player.id))
    for entity in record.state.entities:
        slots.append(Slot(SlotKind.CARD, len(slots), entity_id=entity.id))
    return _Surface(tuple(slots), tuple(range(2, len(slots))))


class TestTheAffectedMask:
    def test_a_playability_record_trains_no_affected_output_and_an_effect_record_does(self):
        decision = _fixture()[_SHREDDERS_TECHNIQUE]
        resolution = _fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"]
        records = [decision, resolution]
        batch = entity_target_tensors(
            [_surface_of(r) for r in records], [derive_targets(r) for r in records],
            PER_ENTITY_FIELDS,
        )
        assert batch.trains_affected.tolist() == [False, True]
        assert not batch.affected_scored[0].any()
        assert batch.affected_scored[1].equal(batch.real[1])

    def test_target_legal_trains_on_every_entity_slot_of_the_decision(self):
        """Story 5 acceptance 3, as the loss reads it: scored on every card
        and player slot, none of them affected."""
        record = _fixture()[_SHREDDERS_TECHNIQUE]
        surface = _surface_of(record)
        batch = entity_target_tensors(
            [surface], [derive_targets(record)], (FIELDS_BY_NAME["target_legal"],),
        )
        assert not batch.affected.any()
        assert batch.scored("target_legal")[0].sum() == len(surface.entity_slots)
        legal = set(record.payload.candidates[0].legal_targets)
        values = batch.fields.values["target_legal"][0]
        for column, slot in enumerate(surface.entity_slots):
            subject = surface.slots[slot].subject_id
            assert values[column] == (1.0 if subject in legal else 0.0), subject

    def test_the_affected_term_skips_a_record_that_does_not_train_it(self):
        torch.manual_seed(0)
        outputs = torch.randn(2, 3, PER_ENTITY_WIDTH)
        affected_target = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        targets = make_entity_targets(affected_target)
        targets = type(targets)(
            targets.affected_target, targets.fields, targets.mask, targets.index,
            torch.tensor([True, False]),
        )
        loss, parts = per_entity_loss(
            outputs, targets,
            EntityLossScoring(fields=(), report_parts=True),
        )
        expected = functional.binary_cross_entropy_with_logits(
            outputs[0, :, AFFECTED_INDEX], affected_target[0], reduction="sum",
        ) / 2
        assert torch.allclose(loss, expected)
        assert parts.as_dict()["affected"] == float(expected)


class TestUnconditionalFields:
    def test_a_legality_field_trains_where_the_affected_target_is_off(self):
        affected_target = torch.zeros(1, 3)
        values = {"target_legal": torch.tensor([[1.0, 0.0, 1.0]]),
                  "damage_taken": torch.zeros(1, 3)}
        targets = make_entity_targets(affected_target, fields_everywhere(values))
        assert targets.scored("target_legal").all()
        assert not targets.scored("damage_taken").any()

    def test_every_legality_field_is_unconditional_and_no_other_is(self):
        free = {spec.name for spec in PER_ENTITY_FIELDS if not spec.affected_only}
        assert free == {"target_legal", "attacker_legal", "blocker_legal", "min_blockers",
                        "attack_target_legal", "combat_requirement"}

    def test_the_legality_terms_score_the_unaffected_entities(self):
        torch.manual_seed(1)
        outputs = torch.randn(1, 3, PER_ENTITY_WIDTH)
        values = {"attack_target_legal": torch.tensor([[1.0, 0.0, 1.0]])}
        targets = make_entity_targets(torch.zeros(1, 3), fields_everywhere(values))
        spec = FIELDS_BY_NAME["attack_target_legal"]
        _, parts = per_entity_loss(
            outputs, targets,
            EntityLossScoring(fields=(spec,), report_parts=True),
        )
        start, _ = FIELD_SLICES[spec.name]
        expected = functional.binary_cross_entropy_with_logits(
            outputs[0, :, start], values["attack_target_legal"][0], reduction="sum",
        )
        assert abs(parts.as_dict()["attack_target_legal"] - float(expected)) < 1e-5



def test_a_plan_built_ahead_scores_as_the_one_the_loss_builds():
    """A training step's worker builds its loss plan, which reaches the
    training process through the step's shared buffer; the loss scores with
    it exactly as with the plan it builds itself from the same targets."""
    from dataclasses import replace

    from effects.domain.effect_losses import EntityLossPlan
    from effects.domain.output_layout import DISPERSED_FIELDS
    from effects.infrastructure.tensor_packing import pack, unpack

    records = [r for r in _fixture().values() if r.kind.value != "turn_action"][:24]
    targets = entity_target_tensors(
        [_surface_of(r) for r in records], [derive_targets(r) for r in records],
        PER_ENTITY_FIELDS,
    )
    generator = torch.Generator().manual_seed(3)
    outputs = torch.randn(len(records), targets.mask.shape[1], PER_ENTITY_WIDTH,
                          generator=generator)
    scoring = EntityLossScoring(
        fields=PER_ENTITY_FIELDS, report_parts=True,
        log_dispersion=torch.randn(len(DISPERSED_FIELDS), generator=generator),
    )
    ahead = unpack(pack(EntityLossPlan.of(targets, PER_ENTITY_FIELDS)))
    assert len(ahead.layout.groups) > 1
    built_here = per_entity_loss(outputs, targets, scoring)
    planned = per_entity_loss(outputs, targets, replace(scoring, plan=ahead))
    assert torch.equal(planned[0], built_here[0])
    assert planned[1].names == built_here[1].names
    assert torch.equal(planned[1].values, built_here[1].values)
