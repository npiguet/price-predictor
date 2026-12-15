"""Every layout tuple read off an enum is the literal tuple a checkpoint trained on.

The input one-hots and the head's columns index tensors by position, so an
enum that gained, lost or reordered a member would move every checkpoint's
reading without a shape changing. Each tuple is pinned here as the literal it
replaced, and to plain strings, so nothing serialized from it changes either.
"""

from __future__ import annotations

import pytest

from effects.domain.card_features import card_features, card_segments
from effects.domain.field_types import DIRECTIONS
from effects.domain.input_layout import SlotKind, act_features, global_features, player_features
from effects.domain.input_vocabularies import (
    COMBAT_SUBSTEPS,
    ENTITY_ROLES,
    PENDING_EVENT_MODES,
    ZONES,
    one_hot,
)
from effects.domain.output_layout import (
    AT_LEAST_SLICES,
    CREATED_OBJECTS_WIDTH,
    CREATED_SLOT_WIDTH,
    DURATIONS,
    GLOBAL_WIDTH,
    LIBRARY_EVENTS,
    OTHER_COUNTER,
    PER_ENTITY_WIDTH,
    VALUE_SLICES,
    VALUE_WIDTH,
    VERDICT_WIDTH,
    ZONE_OUTCOMES,
    HeadField,
    counter_field,
)
from effects.domain.output_vocabularies import KEYWORDS_CHANGED, SUBTYPES_CHANGED
from effects.domain.slot_widths import layout_widths
from effects.infrastructure.record_codec import record_from_dict
from tests.unit.effects.builders import gen3_fixture_records

_PINNED = [
    (COMBAT_SUBSTEPS, ("first_strike", "regular")),
    (ZONES, ("battlefield", "stack", "hand", "graveyard", "library", "exile", "command")),
    (ENTITY_ROLES, ("tier", "library_card", "exiled_with", "mutate_component", "last_known")),
    (DURATIONS, ("instant", "end_of_turn", "permanent")),
    (LIBRARY_EVENTS, ("scry", "surveil", "tutor", "reveal", "reorder", "shuffle")),
    (ZONE_OUTCOMES, (
        "stayed", "died", "exiled", "to_hand", "library_top", "library_bottom",
        "face_changed", "phased_out", "blinked", "countered",
        "entered", "shuffled_into_library", "to_command", "ceased_to_exist", "phased_in",
    )),
    (DIRECTIONS, ("negative", "zero", "positive")),
]


@pytest.mark.parametrize(("derived", "literal"), _PINNED)
def test_a_derived_vocabulary_is_its_literal_tuple_of_plain_strings(derived, literal):
    assert derived == literal
    assert all(type(member) is str for member in derived)


def test_the_generated_counter_fields_keep_their_names():
    assert counter_field("M1M1") == "counters_delta_m1m1"
    assert counter_field(OTHER_COUNTER) == HeadField.COUNTERS_DELTA_OTHER == "counters_delta_other"


def test_the_heads_keep_their_widths():
    """Gen-3's widths (root spec § 11.3) over every subtype and keyword Forge
    knows: 565 subtypes and 203 keywords. The per-entity head is 1,087 columns
    beside the lists plus a gained and a lost column per subtype and keyword
    (932 of the 1,132 for the 233 counter fields); a created-objects slot is 33
    columns beside the lists plus one per subtype and keyword, and the head holds
    four slots and one column besides. The verdict head's 169 are 136 for the
    cost adjustment's 34 mana symbols and 4 for the resolution outcome (FR-052:
    resolved, fizzled, partially fizzled, declined). The widths move only when
    Forge adds a subtype or a keyword and the lists are regenerated."""
    listed = len(SUBTYPES_CHANGED) + len(KEYWORDS_CHANGED)
    assert (len(SUBTYPES_CHANGED), len(KEYWORDS_CHANGED)) == (565, 203)
    assert PER_ENTITY_WIDTH == 1087 + 2 * listed
    assert CREATED_SLOT_WIDTH == 33 + listed
    assert CREATED_OBJECTS_WIDTH == 4 * CREATED_SLOT_WIDTH + 1
    assert VERDICT_WIDTH == 169
    assert GLOBAL_WIDTH == 7
    assert VALUE_WIDTH == 541


def test_the_card_slot_keeps_its_width_and_parts():
    """A card slot is 576 features in 20 parts. A combat record's damage
    assignment is no part of it: it reads the first-strike rule
    without the keyword. The role is: six columns, the five
    of :data:`ENTITY_ROLES` and "other". The pending event's part is six
    columns: a pending event, the card is its subject, its source, its
    defender, among its blockers, its cause; a face-down card's real face
    is 27 (types, colours, mana value, printed power and toughness, the
    subtype count); the hidden keywords' three: can't block, can't attack, must be blocked
    (finding 4.8, CPD1 G-4). The width moves with the kept keyword flags and the other lists
    the parts one-hot over."""
    record = record_from_dict(gen3_fixture_records()[0])
    entity = record.state.entities[0]
    assert len(card_features(entity, record)) == 576
    assert list(card_segments(entity, record)) == [
        "characteristics", "face_state", "real_face", "mana_cost", "printed_loyalty_defense",
        "status", "role", "keyword_flags", "hidden_keywords", "relation_to_act",
        "designations", "x_paid",
        "chosen", "costs_paid", "history", "order_rank", "stack_extras",
        "pending_event", "command_zone", "comparable_amounts",
    ]


def test_the_global_and_player_slots_keep_their_widths():
    """The ``[GLOBAL]`` slot is 325 features, 182 of them the pending event's
    mode, one-hot over the 180 :data:`PENDING_EVENT_MODES` and "other", and
    its combat bit, and 16 its from- and to-zone, each one-hot over
    :data:`ZONES` and "other"; a player slot is 116, three the pending
    event's subject, defender and cause."""
    assert len(PENDING_EVENT_MODES) == 180
    widths = layout_widths()
    assert (widths[SlotKind.GLOBAL], widths[SlotKind.PLAYER]) == (325, 116)
    assert widths[SlotKind.CARD] == 576


# The modes the 2026-11-23 pilot's pending events carried that the hand-made list lacked.
_PILOT_MODES_ONCE_OTHER = (
    "DamageAll", "BecomesCrewed", "Scry", "FullyUnlock", "BecomeMonarch", "PhaseIn",
    "FlippedCoin", "CounterAddedAll", "Discover", "Saddled", "Foretell", "CaseSolved",
    "Explores", "Countered", "Forage", "Trains",
)


@pytest.mark.parametrize("mode", _PILOT_MODES_ONCE_OTHER)
def test_a_mode_the_pilot_fired_has_a_slot_of_its_own(mode):
    """The list is Forge's trigger and replacement names, not a survey: a mode
    off the survey fell into "other" (CPD1 G-3)."""
    assert one_hot(mode, PENDING_EVENT_MODES).index(1.0) < len(PENDING_EVENT_MODES)


def test_the_layout_widths_are_what_the_slot_builders_emit_on_real_records():
    """The widths are constants of the layout, computed once from a blank
    record: every slot of every fixture record is as wide."""
    widths = layout_widths()
    for record in map(record_from_dict, gen3_fixture_records()):
        assert len(global_features(record)) == widths[SlotKind.GLOBAL]
        assert len(act_features(record)) == widths[SlotKind.ACT]
        for player in record.state.players:
            assert len(player_features(player, record)) == widths[SlotKind.PLAYER]
        for entity in record.state.entities:
            assert len(card_features(entity, record)) == widths[SlotKind.CARD]


def test_the_value_head_keeps_its_slices():
    """Each value target as wide as a per-entity field of its type: one column
    for a count or a cost flag, four for a signed change."""
    assert VALUE_SLICES == {
        "damage": (0, 1), "power_change": (1, 5), "toughness_change": (5, 9),
        "counters_placed": (9, 10), "counters_removed": (10, 11), "cards_drawn": (11, 12),
        "mana_w": (12, 13), "mana_u": (13, 14), "mana_b": (14, 15), "mana_r": (15, 16),
        "mana_g": (16, 17), "mana_c": (17, 18), "mana_generic": (18, 19),
        "cost_taps": (19, 20), "cost_sacrifices": (20, 21),
    }
    assert list(AT_LEAST_SLICES) == [
        "damage", "power_change", "toughness_change", "counters_placed",
        "counters_removed", "cards_drawn", "mana_w", "mana_u", "mana_b", "mana_r",
        "mana_g", "mana_c", "mana_generic",
    ]
    assert AT_LEAST_SLICES["damage"] == (21, 61)


# ── every list a checkpoint's columns hang on is recorded ──

#: Module-level name lists no column hangs on by itself, each with the
#: recorded list that carries it.
_RECORDED_THROUGH = {
    "OVERLAY_KEYWORDS": "keywords_changed, which begins with them",
    "FAMILIES": "relation_types, derived from them",
    "PER_ENTITY_TERMS": "per_entity_head",
    "MANA_LADDER": "per_entity_head, its three fields",
    "DISPERSED_FIELDS": "per_entity_head, the fields' types",
    "CREATED_SLOT_COLUMNS": "created_objects_head, each under its term",
    "CREATED_TERMS": "created_objects_head, each term before its columns",
    "CREATED_DISPERSED": "created_objects_head",
    "VERDICT_BITS": "verdict_head",
    "VALUE_DISPERSED": "value_head, the targets' types",
}


def _recorded_lists() -> set[tuple[str, ...]]:
    from effects.domain.checkpoint_layout import LAYOUT_VOCABULARIES

    return {tuple(names) for _, names in LAYOUT_VOCABULARIES}


def _layout_modules():
    from effects.domain import (
        card_features,
        field_types,
        forge_vocabularies,
        input_layout,
        input_vocabularies,
        kept_keyword_flags,
        output_layout,
        output_vocabularies,
        relation_types,
        slot_lines,
        slot_relations,
        surface_builder,
    )

    return (input_vocabularies, input_layout, card_features, slot_lines, slot_relations,
            surface_builder, output_layout, field_types, forge_vocabularies,
            kept_keyword_flags, output_vocabularies, relation_types)


def _is_public_constant(name: str) -> bool:
    return name.isupper() and not name.startswith("_")


def _is_name_list(value) -> bool:
    members = value if isinstance(value, tuple | frozenset) else ()
    return bool(members) and all(type(member) is str for member in members)


def _name_lists(module):
    """A module's public name lists, a set by its sorted members."""
    for name, value in vars(module).items():
        if _is_public_constant(name) and _is_name_list(value):
            yield name, tuple(sorted(value)) if isinstance(value, frozenset) else value


def test_every_name_list_of_the_layout_modules_is_recorded():
    """A new list a slot one-hots over or a head names columns by is recorded
    by a checkpoint from its first line, or the test names it."""
    recorded = _recorded_lists()
    missing = sorted({
        f"{module.__name__}.{name}"
        for module in _layout_modules() for name, names in _name_lists(module)
        if names not in recorded and name not in _RECORDED_THROUGH
    })
    assert missing == []


def test_every_head_fields_classes_and_members_are_recorded():
    from effects.domain.output_layout import (
        GLOBAL_LAYOUT,
        PER_ENTITY_FIELDS,
        VERDICT_LAYOUT,
    )

    recorded = _recorded_lists()
    lists = [(spec.name, spec.classes) for spec in PER_ENTITY_FIELDS]
    lists += [(spec.name, names) for layout in (VERDICT_LAYOUT, GLOBAL_LAYOUT)
              for spec in layout.fields for names in (spec.classes, spec.members)]
    assert [str(name) for name, names in lists if names and names not in recorded] == []


def test_the_slot_kinds_and_the_heads_are_recorded():
    from effects.domain.checkpoint_layout import LAYOUT_VOCABULARIES

    names = dict(LAYOUT_VOCABULARIES)
    assert names["slot_kinds"] == tuple(kind.name for kind in SlotKind)
    assert {"per_entity_head", "created_objects_head", "verdict_head", "global_head",
            "value_head"} <= names.keys()


def test_the_created_objects_head_records_its_terms_and_their_columns():
    """The head's columns and their grouping into loss terms are one record: a
    regrouping changes the terms a run's denominators are keyed by."""
    from effects.domain.checkpoint_layout import LAYOUT_VOCABULARIES
    from effects.domain.output_layout import CREATED_SLOT_COLUMNS, CREATED_TERMS

    recorded = dict(LAYOUT_VOCABULARIES)["created_objects_head"]
    assert [name for name in recorded if "=" not in name] == list(CREATED_TERMS)
    assert [name.split("=", 1)[1] for name in recorded if "=" in name] == list(
        CREATED_SLOT_COLUMNS)
    assert f"subtypes=subtype_{SUBTYPES_CHANGED[0]}" in recorded


def test_the_per_entity_head_records_the_term_each_counter_field_shares():
    """Every counter type's field is summed into one loss term: a regrouping
    changes the terms a run's denominators are keyed by, so it is recorded."""
    from effects.domain.checkpoint_layout import LAYOUT_VOCABULARIES
    from effects.domain.output_layout import (
        COUNTERS_DELTA_TERM,
        PER_ENTITY_TERM_FIELDS,
        counter_field,
    )

    recorded = dict(LAYOUT_VOCABULARIES)["per_entity_head"]
    shared = [name.split("~") for name in recorded if "~" in name]
    assert {term for _, term in shared} == {COUNTERS_DELTA_TERM}
    assert tuple(name for name, _ in shared) == PER_ENTITY_TERM_FIELDS[COUNTERS_DELTA_TERM]
    assert f"{counter_field('P1P1')}~{COUNTERS_DELTA_TERM}" in recorded
