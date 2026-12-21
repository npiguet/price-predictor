"""The verdict, created-objects and global heads' gen-3 outputs.

Root spec section 11.2 puts the outputs on the acting ability on the verdict
head, section 11.5 gives it a ``timing`` column and one per failed check, and
section 11.1 adds a global head beside the created-objects head for what
belongs to no card or player.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace

import pytest
import torch

from effects.domain.aux_head_targets import (
    cost_adjustment,
    created_objects_targets,
    global_targets,
    mana_symbols,
    verdict_targets,
)
from effects.domain.aux_heads import AUX_HEADS, SHIPPED_HEADS, Head
from effects.domain.event_schema import Event, EventType
from effects.domain.field_kinds import FIELD_KINDS, FieldScoring
from effects.domain.field_types import FieldType
from effects.domain.input_layout import MAGNITUDE_CAP
from effects.domain.input_vocabularies import CARD_TYPES, MANA_SYMBOLS
from effects.domain.output_layout import (
    CREATED_KINDS,
    CREATED_OBJECT_SLOTS,
    CREATED_OBJECTS_WIDTH,
    CREATED_SLOT_WIDTH,
    DAY_NIGHT_CHANGES,
    FAILED_CHECKS,
    GLOBAL_LAYOUT,
    GLOBAL_WIDTH,
    REPLACEMENT_RESULTS,
    RESOLUTION_OUTCOMES,
    TURN_STRUCTURE_CHANGES,
    VERDICT_BITS,
    VERDICT_LAYOUT,
    VERDICT_WIDTH,
    CreatedSlot,
    RecordField,
    RecordHeadLayout,
)
from effects.domain.output_vocabularies import SUBTYPES_CHANGED
from effects.domain.provenance import ProvenanceKey
from effects.domain.record_head_losses import (
    HeadScoring,
    RecordHeadTargets,
    global_loss,
    record_head_loss,
    record_head_terms,
    verdict_loss,
)
from effects.domain.records import (
    Candidate,
    PlayabilityCheck,
    PlayabilityDecisionPayload,
    PlayabilitySubkind,
    RecordKind,
    ResolutionOutcome,
    ResolutionPayload,
)
from effects.domain.state_snapshot import Refs
from tests.unit.effects.record_builders import make_entity, make_record, make_snapshot

_RUN = "3550376f-3c30-4231-90cd-cc0f1b308e87"


@functools.cache
def _fixture() -> dict:
    from effects.infrastructure.shard_io import read_shard
    from tests.unit.effects.builders import GEN3_RECORDS

    return {record.record_id: record for record in read_shard(GEN3_RECORDS)}


def _column(row, layout, name):
    """``name``'s target values and whether the row sets it."""
    values, mask = row
    start, end = layout.target_slices[name]
    return values[start:end], mask[layout.index[name]]


class TestTheLayouts:
    def test_every_record_field_owns_a_slice_of_its_width_and_the_slices_tile(self):
        for layout, width in ((VERDICT_LAYOUT, VERDICT_WIDTH), (GLOBAL_LAYOUT, GLOBAL_WIDTH)):
            offset = 0
            for spec in layout.fields:
                assert layout.slices[spec.name] == (offset, offset + spec.width)
                offset += spec.width
            assert offset == width == layout.width

    def test_the_verdict_head_names_every_column_the_spec_lists(self):
        names = [str(spec.name) for spec in VERDICT_LAYOUT.fields]
        assert names[:3] == list(VERDICT_BITS)
        assert {"timing", "failed_checks", "cost_adjustment", "resolution_outcome",
                "effects_created", "replacement_result", "mana_paid",
                "trigger_fired"} <= set(names)

    def test_one_failed_check_column_per_check_the_records_name(self):
        """The columns follow ``PlayabilityCheck``: ``script_restriction`` and
        ``land_play_limit`` need no code of their own (FR-053b)."""
        spec = VERDICT_LAYOUT.by_name["failed_checks"]
        assert spec.members == tuple(check.value for check in PlayabilityCheck)
        assert {"script_restriction", "land_play_limit"} <= set(spec.members)

    def test_the_widths(self):
        assert VERDICT_LAYOUT.by_name["cost_adjustment"].width == 4 * len(MANA_SYMBOLS)
        assert VERDICT_LAYOUT.by_name["resolution_outcome"].width == len(RESOLUTION_OUTCOMES)
        assert VERDICT_LAYOUT.by_name["replacement_result"].width == len(REPLACEMENT_RESULTS)
        assert GLOBAL_LAYOUT.by_name["turn_structure_change"].width == len(
            TURN_STRUCTURE_CHANGES)
        assert GLOBAL_LAYOUT.by_name["day_night_change"].width == len(DAY_NIGHT_CHANGES)

    def test_a_record_field_refuses_a_multi_binary(self):
        with pytest.raises(ValueError):
            RecordField("x", FieldType.MULTI_BINARY, classes=("a", "b"))


class TestTheGlobalHead:
    def test_it_is_a_shipped_row_beside_the_created_objects_head(self):
        heads = [spec.head for spec in AUX_HEADS]
        assert heads.index(Head.GLOBAL) == heads.index(Head.CREATED_OBJECTS) + 1
        assert Head.GLOBAL in {spec.head for spec in SHIPPED_HEADS}

    def test_the_model_reads_it_at_global(self):
        from effects.domain.effect_predictor import EffectPredictor, EffectPredictorConfig

        model = EffectPredictor(EffectPredictorConfig(
            global_features=4, act_features=4, player_features=4, card_features=4,
            ability_features=4, e_dim=8,
            d_model=16, n_layers=1, n_heads=2, ff_dim=32,
        ))
        hidden = torch.randn(3, 5, 16)
        assert model.global_outputs(hidden).shape == (3, GLOBAL_WIDTH)
        assert model.verdict(hidden).shape == (3, VERDICT_WIDTH)


class TestVerdictTargets:
    def test_a_candidate_whose_timing_fails_reads_casting_speed(self):
        """Story 5 acceptance 4: ``timing`` 0 and ``casting_speed`` 1."""
        record = _fixture()[f"{_RUN}.0-mwqvqdyrb9c0.33"]
        candidate = record.payload.candidates[0]
        assert candidate.timing is False
        row = verdict_targets(record)
        assert _column(row, VERDICT_LAYOUT, "timing") == ([0.0], True)
        failed, supervised = _column(row, VERDICT_LAYOUT, "failed_checks")
        assert supervised
        named = {check.check for check in candidate.failed_checks}
        assert dict(zip(FAILED_CHECKS, failed)) == {
            check: (1.0 if check in named else 0.0) for check in FAILED_CHECKS
        }
        assert failed[FAILED_CHECKS.index("casting_speed")] == 1.0

    def test_a_decision_sets_its_verdict_bits_and_nothing_of_the_other_kinds(self):
        row = verdict_targets(_fixture()[f"{_RUN}.0-mwqvqdyrb9c0.16"])
        _, mask = row
        set_fields = {str(spec.name) for spec, on in zip(VERDICT_LAYOUT.fields, mask) if on}
        assert set_fields == {*VERDICT_BITS, "timing", "failed_checks", "cost_adjustment"}

    def test_a_cost_half_sets_the_mana_it_paid_and_no_resolution_outcome(self):
        """The resolution outcome is supervised on effect halves only (FR-052):
        a cost half, even one a pre-moments gen-3 shard stamped, sets none."""
        row = verdict_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.412"])
        assert _column(row, VERDICT_LAYOUT, "resolution_outcome")[1] is False
        paid, supervised = _column(row, VERDICT_LAYOUT, "mana_paid")
        assert supervised and sum(paid) == 5.0

    def test_an_effect_half_sets_its_resolution_outcome(self):
        """FR-052: over resolved, fizzled, partially fizzled and declined."""
        record = _fixture()[f"{_RUN}.0-mwqvqdyrb9c0.681"]
        fizzled = replace(record, payload=replace(
            record.payload, events=(), outcome=ResolutionOutcome.FIZZLED))
        assert _column(verdict_targets(fizzled), VERDICT_LAYOUT, "resolution_outcome") == (
            [float(RESOLUTION_OUTCOMES.index("fizzled"))], True)
        assert "countered" not in RESOLUTION_OUTCOMES

    def test_an_effect_half_counts_the_effect_objects_it_created(self):
        row = verdict_targets(_fixture()[f"{_RUN}.0-mwqvqdyrb9c0.681"])
        assert _column(row, VERDICT_LAYOUT, "effects_created") == ([1.0], True)

    def test_a_rewrite_supervises_the_replacement_result(self):
        row = verdict_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.631"])
        assert _column(row, VERDICT_LAYOUT, "replacement_result") == (
            [float(REPLACEMENT_RESULTS.index("replaced"))], True)

    def test_a_trigger_sets_only_whether_it_fired(self):
        row = verdict_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.761"])
        assert sum(row[1]) == 1
        assert _column(row, VERDICT_LAYOUT, "trigger_fired") == ([1.0], True)


@dataclass(frozen=True)
class _Where:
    """Where a decision's candidate sits: its ability index, its source's
    zone and whether it is a land play."""

    index: int = 0
    zone: str = "hand"
    land_play: bool = False


def _decision(charged, printed, where=_Where()):
    key = ProvenanceKey("cardsfolder/l/lightning_blast.txt", 0, "spell", where.index)
    record = make_record(
        RecordKind.PLAYABILITY, subkind=PlayabilitySubkind.DECISION,
        payload=PlayabilityDecisionPayload(candidates=(Candidate(
            ability=(key,), can_play=True, affordable=True, has_legal_target=True,
            cost_after_adjustment={"mana": charged}, land_play=where.land_play,
        ),)),
        state=make_snapshot(
            entities=(make_entity("E1", "Lightning Blast", zone=where.zone, mana_cost=printed),),
            refs=Refs(source="E1"),
        ),
    )
    return record, record.payload.candidates[0]


class TestCostAdjustment:
    def test_a_reduction_is_a_negative_delta_on_its_symbol(self):
        adjustment = cost_adjustment(*_decision("{1}{R}", {"generic": 3, "R": 1}))
        assert adjustment[MANA_SYMBOLS.index("generic")] == -2.0
        assert adjustment[MANA_SYMBOLS.index("R")] == 0.0
        assert sum(abs(value) for value in adjustment) == 2.0

    def test_the_fixture_spells_cast_at_their_printed_cost(self):
        record = _fixture()[f"{_RUN}.0-mwqvqdyrb9c0.50"]
        assert cost_adjustment(record, record.payload.candidates[0]) == [0.0] * len(MANA_SYMBOLS)

    @pytest.mark.parametrize("decision", [
        _Where(index=1),
        _Where(zone="battlefield"),
        _Where(land_play=True),
    ], ids=["an-activated-ability", "on-the-battlefield", "a-land-play"])
    def test_only_a_cast_is_measured_against_the_printed_cost(self, decision):
        assert cost_adjustment(*_decision("{R}", {"R": 1}, decision)) is None

    def test_mana_symbols_reads_forge_costs(self):
        assert mana_symbols("{2}{R}") == {"generic": 2, "R": 1}
        assert mana_symbols("{X}{W/U}{G/P}{0}") == {"X": 1, "W/U": 1, "G/P": 1}
        assert mana_symbols("{H}") is None


def _resolution(*events):
    return make_record(payload=ResolutionPayload(events=tuple(events)))


class TestGlobalTargets:
    def test_turn_structure_and_day_night_changes(self):
        row = global_targets(_resolution(
            Event(type=EventType.TURN_ADDED, subjects=("P0",), params={"count": 2}),
            Event(type=EventType.PHASE_SKIPPED, subjects=("P0",)),
            Event(type=EventType.DAY_NIGHT_CHANGED, params={"to": "night"}),
        ))
        counts, supervised = _column(row, GLOBAL_LAYOUT, "turn_structure_change")
        assert supervised
        assert dict(zip(TURN_STRUCTURE_CHANGES, counts)) == {
            "extra_turns": 2.0, "turns_skipped": 0.0, "extra_phases": 0.0,
            "phases_skipped": 1.0,
        }
        assert _column(row, GLOBAL_LAYOUT, "day_night_change") == (
            [float(DAY_NIGHT_CHANGES.index("became_night"))], True)

    def test_an_ordinary_resolution_changed_neither(self):
        row = global_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"])
        assert _column(row, GLOBAL_LAYOUT, "turn_structure_change") == ([0.0] * 4, True)
        assert _column(row, GLOBAL_LAYOUT, "day_night_change") == (
            [float(DAY_NIGHT_CHANGES.index("unchanged"))], True)

    def test_a_decision_supervises_none(self):
        assert global_targets(_fixture()[f"{_RUN}.0-mwqvqdyrb9c0.33"]) is None


class TestCreatedObjects:
    def test_a_token_group_carries_its_kind_types_and_subtypes(self):
        target, known = created_objects_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"])
        assert len(target) == len(known) == CREATED_OBJECTS_WIDTH
        assert target[CreatedSlot.PRESENT] == 1.0
        assert target[CreatedSlot.KIND + CREATED_KINDS.index("token")] == 1.0
        assert target[CreatedSlot.TYPES + CARD_TYPES.index("artifact")] == 1.0
        assert target[CreatedSlot.SUBTYPES + SUBTYPES_CHANGED.index("treasure")] == 1.0

    def test_what_a_token_event_does_not_say_trains_nothing(self):
        """A ``token_created`` without the controller and the counters, as
        collectors before their ``characteristics`` members wrote it."""
        real = _fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"]
        event = next(e for e in real.payload.events if e.type is EventType.TOKEN_CREATED)
        kept = {k: v for k, v in event.params["characteristics"].items()
                if k not in ("controller", "counters")}
        silent = replace(real, payload=replace(real.payload, events=(
            replace(event, params={**event.params, "characteristics": kept}),)))
        _, known = created_objects_targets(silent)
        unknown = {column for column, said in enumerate(known[:CREATED_SLOT_WIDTH]) if not said}
        assert unknown == {CreatedSlot.POWER, CreatedSlot.TOUGHNESS,  # a Treasure states none
                           *range(CreatedSlot.COUNTERS, CreatedSlot.OTHER_CONTROLLER + 1)}

    def test_the_collector_s_token_event_says_every_column_its_text_states(self):
        """The collector writes the sample token's controller and counters
        (025 ``record-schema-delta.md``, ``token_created``), so a real token
        group trains every column of its slot but a Treasure's power and
        toughness."""
        _, known = created_objects_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"])
        unknown = {column for column, said in enumerate(known[:CREATED_SLOT_WIDTH]) if not said}
        assert unknown == {CreatedSlot.POWER, CreatedSlot.TOUGHNESS}

    def test_a_token_event_naming_its_controller_and_counters_trains_them(self):
        target, known = created_objects_targets(_resolution(Event(
            type=EventType.TOKEN_CREATED,
            params={"count": 1, "token_script_id": "g_x_x_hydra",
                    "characteristics": {"power": 0, "toughness": 0,
                                        "types": "Creature - Hydra",
                                        "controller": "P1", "counters": {"P1P1": 3}}},
        )))
        assert known[CreatedSlot.OTHER_CONTROLLER] and target[CreatedSlot.OTHER_CONTROLLER] == 1.0
        assert target[CreatedSlot.COUNTERS] == 3.0  # P1P1 leads the counter list

    @staticmethod
    def _token(types: str, power: int, toughness: int, **params):
        return created_objects_targets(_resolution(Event(
            type=EventType.TOKEN_CREATED,
            params={"count": 1, "token_script_id": "a_token",
                    "characteristics": {"power": power, "toughness": toughness,
                                        "types": types, "keywords": [],
                                        "controller": "P0", "counters": {}},
                    **params},
        )))

    def test_a_token_counts_its_subtypes_and_keywords_beside_their_splits(self):
        """A 1/1 Human Soldier with flying and vigilance: two subtypes and two
        keywords, each list's count the number of its columns set."""
        from effects.domain.output_vocabularies import KEYWORDS_CHANGED

        target, known = self._token("Creature - Human Soldier", 1, 1,
                                    characteristics={"power": 1, "toughness": 1,
                                                     "types": "Creature - Human Soldier",
                                                     "keywords": ["Flying", "Vigilance"],
                                                     "controller": "P0", "counters": {}})
        assert target[CreatedSlot.SUBTYPE_COUNT] == 2.0
        assert target[CreatedSlot.KEYWORD_COUNT] == 2.0
        assert known[CreatedSlot.SUBTYPE_COUNT] and known[CreatedSlot.KEYWORD_COUNT]
        for name in ("human", "soldier"):
            assert target[CreatedSlot.SUBTYPES + SUBTYPES_CHANGED.index(name)] == 1.0
        for name in ("flying", "vigilance"):
            assert target[CreatedSlot.KEYWORDS + KEYWORDS_CHANGED.index(name)] == 1.0

    def test_a_noncreature_token_trains_no_power_or_toughness(self):
        """Forge writes 0/0 for every token; an Incubator states none."""
        target, known = self._token("Artifact - Incubator", 0, 0)
        assert not known[CreatedSlot.POWER] and not known[CreatedSlot.TOUGHNESS]
        assert known[CreatedSlot.TYPES] and known[CreatedSlot.SUBTYPES]
        assert target[CreatedSlot.TYPES + CARD_TYPES.index("artifact")] == 1.0

    @pytest.mark.parametrize(("types", "power", "toughness"), [
        ("Creature - Goblin", 1, 1),
        ("Artifact Creature - Servo", 1, 1),
        ("Artifact - Vehicle", 3, 2),
    ])
    def test_a_creature_or_vehicle_token_trains_its_power_and_toughness(
        self, types, power, toughness,
    ):
        target, known = self._token(types, power, toughness)
        assert known[CreatedSlot.POWER] and known[CreatedSlot.TOUGHNESS]
        assert (target[CreatedSlot.POWER], target[CreatedSlot.TOUGHNESS]) == (power, toughness)

    def test_a_token_event_without_characteristics_or_script_says_only_the_group(self):
        """An in-place rewrite's outgoing ``token_created`` names its count
        alone: what the tokens are trains nothing."""
        target, known = created_objects_targets(_resolution(Event(
            type=EventType.TOKEN_CREATED, subjects=("P1",),
            params={"mode": "CreateToken", "count": 3, "cause": "E77"},
        )))
        said = {column for column in range(CREATED_SLOT_WIDTH) if known[column]}
        kinds = range(CreatedSlot.KIND, CreatedSlot.TYPES)
        assert said == {CreatedSlot.PRESENT, CreatedSlot.COUNT, *kinds}
        assert target[CreatedSlot.COUNT] == 3.0
        assert target[CreatedSlot.KIND + CREATED_KINDS.index("token")] == 1.0

    def test_a_scripted_token_without_characteristics_says_it_is_scripted(self):
        target, known = created_objects_targets(_resolution(Event(
            type=EventType.TOKEN_CREATED,
            params={"count": 1, "token_script_id": "c_a_clue_draw"},
        )))
        assert known[CreatedSlot.SCRIPTED] and target[CreatedSlot.SCRIPTED] == 1.0
        for column in (CreatedSlot.POWER, CreatedSlot.TOUGHNESS, CreatedSlot.TYPES,
                       CreatedSlot.SUBTYPES, CreatedSlot.KEYWORDS):
            assert not known[column]

    def test_an_empty_slot_trains_its_present_flag_alone(self):
        """A slot no group fills says the group is absent and nothing else:
        its other columns describe no group."""
        _, known = created_objects_targets(_fixture()[f"{_RUN}.2-mwqvqdxrusnv.201"])
        for slot in range(1, CREATED_OBJECT_SLOTS):
            base = slot * CREATED_SLOT_WIDTH
            said = {column for column in range(CREATED_SLOT_WIDTH) if known[base + column]}
            assert said == {CreatedSlot.PRESENT}
        assert known[-1]  # the overflow flag

    def test_a_record_creating_nothing_trains_every_present_flag_and_the_overflow(self):
        target, known = created_objects_targets(_resolution())
        said = {column for column, flag in enumerate(known) if flag}
        assert said == {slot * CREATED_SLOT_WIDTH + CreatedSlot.PRESENT
                        for slot in range(CREATED_OBJECT_SLOTS)} | {CREATED_OBJECTS_WIDTH - 1}
        assert not any(target)

    def test_a_record_s_delayed_triggers_are_one_effect_group(self):
        """``effects_created`` counts delayed triggers beside continuous
        effects; the effect group does too, every delayed trigger of the
        record in one group, apart from any continuous effect."""
        delayed = Event(type=EventType.DELAYED_TRIGGER_CREATED, subjects=("E3",),
                        params={"cause": "E3"})
        target, known = created_objects_targets(_resolution(
            delayed, delayed,
            Event(type=EventType.CONTINUOUS_EFFECT_CREATED, params={"layers": ""}),
        ))
        groups = [
            (target[base + CreatedSlot.KIND + CREATED_KINDS.index("effect")],
             target[base + CreatedSlot.COUNT])
            for base in range(0, CREATED_OBJECTS_WIDTH - 1, CREATED_SLOT_WIDTH)
            if target[base + CreatedSlot.PRESENT]
        ]
        assert groups == [(1.0, 2.0), (1.0, 1.0)]
        assert known[CreatedSlot.COUNT] and known[CreatedSlot.KIND]

    def test_a_card_made_is_no_group_and_no_kind(self):
        """No kept record carries ``card_made``: build-corpus drops every card
        whose script uses MakeCard (``card_printings``), Forge's one writer of
        it, so the head has no card kind and the event no column."""
        from effects.domain.effect_targets import unsupervised_kind

        made = Event(type=EventType.CARD_MADE,
                     params={"card_name": "Lightning Bolt", "count": 2, "to_zone": "Hand"})
        target, _ = created_objects_targets(_resolution(
            made, Event(type=EventType.CONTINUOUS_EFFECT_CREATED, params={"layers": "Unblockable"}),
        ))
        kinds = [
            CREATED_KINDS[target[base + CreatedSlot.KIND:base + CreatedSlot.TYPES].index(1.0)]
            for base in range(0, CREATED_OBJECTS_WIDTH - 1, CREATED_SLOT_WIDTH)
            if target[base + CreatedSlot.PRESENT]
        ]
        assert kinds == ["effect"]
        assert CREATED_KINDS == ("token", "effect")
        assert unsupervised_kind(made) == "card_made"


class TestRecordHeadLosses:
    def test_members_score_as_each_member_alone(self):
        generator = torch.Generator().manual_seed(5)
        prediction = torch.randn(3, VERDICT_WIDTH, generator=generator)
        target = torch.zeros(3, VERDICT_LAYOUT.target_width)
        start, end = VERDICT_LAYOUT.target_slices["cost_adjustment"]
        target[:, start:end] = torch.randint(-2, 3, (3, end - start), generator=generator).float()
        mask = torch.zeros(3, len(VERDICT_LAYOUT.fields), dtype=torch.bool)
        mask[:, VERDICT_LAYOUT.index["cost_adjustment"]] = True
        out_start, _ = VERDICT_LAYOUT.slices["cost_adjustment"]
        kind = FIELD_KINDS[FieldType.SIGNED_DELTA]
        dispersion = torch.linspace(-1.0, 2.0, len(VERDICT_LAYOUT.dispersed))
        shared = dispersion[VERDICT_LAYOUT.dispersion_index["cost_adjustment"]]
        expected = sum(
            kind.loss(prediction[:, out_start + 4 * m:out_start + 4 * m + 4],
                      target[:, start + m], FieldScoring(1, 40.0, shared))
            for m in range(end - start)
        ) / 3
        assert torch.allclose(
            verdict_loss(
                prediction, RecordHeadTargets(target, mask), HeadScoring(log_dispersion=dispersion),
            ),
            expected, rtol=1e-5,
        )

    def test_an_unsupervised_batch_scores_nothing(self):
        prediction = torch.randn(2, GLOBAL_WIDTH)
        target = torch.zeros(2, GLOBAL_LAYOUT.target_width)
        mask = torch.zeros(2, len(GLOBAL_LAYOUT.fields), dtype=torch.bool)
        assert float(global_loss(prediction, RecordHeadTargets(target, mask), HeadScoring())) == 0.0
        assert float(record_head_loss(
            prediction, RecordHeadTargets(target, mask.any(-1)), GLOBAL_LAYOUT, HeadScoring(),
        )) == 0.0

    def test_a_categorical_target_reads_its_class_index(self):
        prediction = torch.zeros(1, GLOBAL_WIDTH)
        start, _ = GLOBAL_LAYOUT.slices["day_night_change"]
        prediction[0, start + 1] = 10.0  # became_night
        target = torch.zeros(1, GLOBAL_LAYOUT.target_width)
        column, _ = GLOBAL_LAYOUT.target_slices["day_night_change"]
        mask = torch.zeros(1, 2, dtype=torch.bool)
        mask[0, GLOBAL_LAYOUT.index["day_night_change"]] = True
        target[0, column] = 1.0
        right = float(global_loss(prediction, RecordHeadTargets(target, mask), HeadScoring()))
        target[0, column] = 0.0
        assert right < float(
            global_loss(prediction, RecordHeadTargets(target, mask), HeadScoring()),
        )


def _random_record_head(layout, records: int, seed: int, *, weighted: bool):
    """A prediction, targets valid where set and garbage elsewhere, a mask
    (floating weights when ``weighted``), and log-dispersions."""
    generator = torch.Generator().manual_seed(seed)
    prediction = torch.randn(records, layout.width, generator=generator, requires_grad=True)
    target = torch.zeros(records, layout.target_width)
    for spec in layout.fields:
        first, last = layout.target_slices[spec.name]
        high = spec.arity if spec.type is FieldType.CATEGORICAL else 7
        low = -3 if spec.type is FieldType.SIGNED_DELTA else 0
        target[:, first:last] = torch.randint(low, max(high, 2), (records, last - first),
                                              generator=generator).float()
    flags = torch.rand(records, len(layout.fields), generator=generator) < 0.6
    for spec_position, spec in enumerate(layout.fields):
        first, last = layout.target_slices[spec.name]
        target[~flags[:, spec_position], first:last] = -1e9
    mask = (flags * torch.rand(records, len(layout.fields), generator=generator).add(0.5)
            if weighted else flags)
    dispersion = torch.randn(len(layout.dispersed), generator=generator, requires_grad=True)
    return _RecordHeadCase(layout, prediction, RecordHeadTargets(target, mask), dispersion)


@dataclass(frozen=True)
class _RecordHeadCase:
    """A per-record head's random prediction, targets and log-dispersions."""

    layout: RecordHeadLayout
    prediction: torch.Tensor
    targets: RecordHeadTargets
    dispersion: torch.Tensor

    def field_alone(self, position: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Field ``position`` scored over the records that set it alone, as a
        reference: those records, and each one's terms summed."""
        layout, spec = self.layout, self.layout.fields[position]
        picked = self.targets.mask[:, position] != 0
        start, end = layout.slices[spec.name]
        first, last = layout.target_slices[spec.name]
        predicted = self.prediction[picked][:, start:end].float().reshape(
            -1, spec.count, spec.type.width(spec.arity))
        scoring = FieldScoring(spec.arity, MAGNITUDE_CAP, self.dispersion[
            layout.dispersion_index[spec.name]] if spec.type.has_magnitude else None)
        terms = FIELD_KINDS[spec.type].terms(
            predicted, self.targets.target[picked][:, first:last], scoring)
        return picked, terms.reshape(terms.shape[0], -1).sum(-1)


def _one_field_at_a_time_rows(case: _RecordHeadCase) -> torch.Tensor:
    """Each field's terms on each record that sets it, scored a field at a time."""
    out = torch.zeros(case.prediction.shape[0], len(case.layout.fields))
    for position in range(len(case.layout.fields)):
        picked, per_record = case.field_alone(position)
        out = out.index_put((picked.nonzero().squeeze(1), torch.tensor(position)), per_record)
    return out


def _one_field_at_a_time_sums(case: _RecordHeadCase) -> torch.Tensor:
    """Each field's terms summed over the records that set it, each at its
    weight, scored a field at a time."""
    mask = case.targets.mask
    sums = []
    for position in range(len(case.layout.fields)):
        picked, per_record = case.field_alone(position)
        weight = mask[picked, position].float() if mask.is_floating_point() else 1.0
        sums.append((per_record * weight).sum())
    return torch.stack(sums)


@pytest.mark.parametrize("layout", [VERDICT_LAYOUT, GLOBAL_LAYOUT], ids=["verdict", "global"])
@pytest.mark.parametrize("weighted", [False, True], ids=["set", "weighted"])
def test_a_record_head_scores_as_each_field_scored_alone_would(layout, weighted):
    """Every field scored on every record, the unset ones dropped, gives the
    sums, per-record terms and gradients of scoring each field over the
    records that set it; garbage in an unset target reaches none of them."""
    from effects.domain.record_head_losses import record_head_row_terms

    case = _random_record_head(layout, 11, 5, weighted=weighted)
    prediction, targets, dispersion = case.prediction, case.targets, case.dispersion
    scoring = HeadScoring(log_dispersion=dispersion)
    for rows, score, reference in ((False, record_head_terms, _one_field_at_a_time_sums),
                                   (True, record_head_row_terms, _one_field_at_a_time_rows)):
        if rows and weighted:
            continue
        got = score(prediction, targets, layout, scoring)
        expected = reference(case)
        assert torch.allclose(got, expected, rtol=1e-5, atol=1e-6)
        got_grads = torch.autograd.grad(got.sum(), (prediction, dispersion))
        expected_grads = torch.autograd.grad(expected.sum(), (prediction, dispersion))
        for got_grad, expected_grad in zip(got_grads, expected_grads):
            assert torch.isfinite(got_grad).all()
            assert torch.allclose(got_grad, expected_grad, rtol=1e-5, atol=1e-6)
