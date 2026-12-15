"""The effect predictor's output layout: every field, slot and bit, and where it sits.

A field is scored on an affected entity only where present (FR-077, FR-081):
the record wrote a value, or the field has a **silent** value — what "affected,
and nothing said" means where absence is itself an observation (no damage, no
counters). The silent value applies only where the record's sampling class
supervises the field and the entity is the field's scope, and never on a
cost half, which names what it paid and nothing else; the tap state, the
durations and the legality bits have none.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from effects.domain.field_types import FieldType
from effects.domain.forge_vocabularies import NAMED_COUNTERS
from effects.domain.input_layout import THERMOMETER_STEPS
from effects.domain.input_vocabularies import (
    CARD_TYPES,
    FACE_STATES,
    MANA_SYMBOLS,
    SUPERTYPES,
)
from effects.domain.output_vocabularies import KEYWORDS_CHANGED, SUBTYPES_CHANGED
from effects.domain.records import PlayabilityCheck, ResolutionOutcome, RewriteResult
from effects.domain.sampling import SamplingClass
from effects.domain.state_snapshot import COLORS, normalize_counter_type
from effects.domain.value_targets import VALUE_TARGETS

#: The counter types the head's ``counters_delta`` outputs name; the input
#: reads every named counter (:data:`NAMED_COUNTERS`) instead.
COUNTER_TYPES: tuple[str, ...] = (
    "P1P1", "M1M1", "LOYALTY", "CHARGE", "TIME", "STUN", "SHIELD", "OIL",
    "POISON", "EXPERIENCE", "KI", "LEVEL", "LORE", "DEFENSE",
)
#: Keywords the head's ``keywords_gained``/``keywords_lost`` outputs track; the
#: eight damage-step keywords must be among them. The input's keyword flags
#: are :data:`KEPT_KEYWORD_FLAGS` instead (root spec § 9.6).
OVERLAY_KEYWORDS: tuple[str, ...] = (
    "first_strike", "double_strike", "deathtouch", "lifelink", "trample",
    "indestructible", "wither", "infect",
    "flying", "reach", "vigilance", "haste", "menace", "hexproof", "shroud",
    "defender", "protection", "ward", "flash", "banding", "fear", "intimidate",
    "horsemanship", "skulk", "shadow", "unblockable", "annihilator",
)



class ZoneOutcome(StrEnum):
    """Where an entity ends up, a closed vocabulary (FR-077)."""

    STAYED = "stayed"
    TO_GRAVEYARD = "died"
    EXILED = "exiled"
    TO_HAND = "to_hand"
    LIBRARY_TOP = "library_top"
    LIBRARY_BOTTOM = "library_bottom"
    FACE_CHANGED = "face_changed"
    PHASED_OUT = "phased_out"
    BLINKED = "blinked"
    COUNTERED = "countered"
    # Gen-3 (root spec § 11.3), appended so every earlier class keeps its column.
    #: Onto the battlefield from anywhere but a blink: a permanent spell
    #: resolving, a reanimation, a land put onto the battlefield.
    ENTERED = "entered"
    SHUFFLED_INTO_LIBRARY = "shuffled_into_library"
    TO_COMMAND = "to_command"
    #: Moved to no zone at all (a token or a copy leaving the game's zones).
    CEASED_TO_EXIST = "ceased_to_exist"
    PHASED_IN = "phased_in"


#: The designations whose change a record writes, in the head's column order:
#: goad's ``restriction_change`` and phasing's ``phased``. The connector writes no
#: event for any other designation of ``input_vocabularies.DESIGNATIONS`` (its
#: ``StateFlag`` list holds none), and a column nothing writes is deleted.
DESIGNATIONS_CHANGED: tuple[str, ...] = ("goaded", "phased_out")

#: The zone outcomes in the head's column order, which a target stores as an index.
ZONE_OUTCOMES: tuple[str, ...] = tuple(outcome.value for outcome in ZoneOutcome)


class Duration(StrEnum):
    """How long a lasting change lasts, in the record's spelling (FR-077)."""

    INSTANT = "instant"
    END_OF_TURN = "end_of_turn"
    PERMANENT = "permanent"


class LibraryEvent(StrEnum):
    """What a player's library underwent, the library-events field's members."""

    SCRY = "scry"
    SURVEIL = "surveil"
    TUTOR = "tutor"
    REVEAL = "reveal"
    REORDER = "reorder"
    SHUFFLE = "shuffle"


#: The durations and library events in the head's column order. Append to
#: the enums, never reorder: a target stores a position.
DURATIONS: tuple[str, ...] = tuple(duration.value for duration in Duration)
LIBRARY_EVENTS: tuple[str, ...] = tuple(event.value for event in LibraryEvent)


#: Classes whose records list every outcome event of what they describe, so an
#: affected entity no event of a kind names underwent none of that kind.
_EFFECTFUL = frozenset({
    SamplingClass.RESOLUTION_EFFECT, SamplingClass.REWRITE, SamplingClass.COMBAT,
})
#: A resolution's cost half, which names what its payment did and nothing
#: else: it supervises the zone outcome, tap state, counters
#: and life it paid with, at the entities that paid them, and no silence of
#: it says nothing changed (:attr:`FieldSpec.silent_by`).
_COST_HALVES = frozenset({SamplingClass.RESOLUTION_COST})
#: The effectful classes plus a cost half's payment.
_PAID = _EFFECTFUL | _COST_HALVES
#: The effectful classes plus ``continuous``, whose contribution names every
#: P/T, keyword, type and colour change its static makes to the entity.
_STATIC_CHANNELS = _EFFECTFUL | {SamplingClass.CONTINUOUS}
#: A continuous record alone, whose contributions name every ability a
#: static grants or takes.
_CONTINUOUS = frozenset({SamplingClass.CONTINUOUS})
#: A resolution's effect half alone: what a field whose event an effect
#: API's clause rule or a command-zone reading writes says nothing about on
#: any other record.
_EFFECT_HALVES = frozenset({SamplingClass.RESOLUTION_EFFECT})


class HeadField(StrEnum):
    """The per-entity fields code names one by one; the counter fields are
    generated per counter type, so their builder names them."""

    ZONE_OUTCOME = "zone_outcome"
    TAP_STATE = "tap_state"
    DAMAGE_TAKEN = "damage_taken"
    POWER_DELTA = "power_delta"
    TOUGHNESS_DELTA = "toughness_delta"
    PT_DURATION = "pt_duration"
    COUNTERS_CHANGED = "counters_changed"
    COUNTERS_DELTA = "counters_delta"
    COUNTERS_SPLIT = "counters_split"
    TYPES_GAINED = "types_gained"
    TYPES_LOST = "types_lost"
    COLORS_GAINED = "colors_gained"
    COLORS_LOST = "colors_lost"
    TYPE_COLOR_DURATION = "type_color_duration"
    KEYWORDS_GAINED = "keywords_gained"
    KEYWORDS_LOST = "keywords_lost"
    CONTROL_CHANGE = "control_change"
    ATTACHED_TO_CHANGE = "attached_to_change"
    LIFE_DELTA = "life_delta"
    CARDS_DRAWN = "cards_drawn"
    CARDS_DISCARDED = "cards_discarded"
    CARDS_MILLED = "cards_milled"
    LIBRARY_EVENTS = "library_events"
    MANA_CHANGED = "mana_changed"
    MANA_DELTA = "mana_delta"
    MANA_SPLIT = "mana_split"
    POISON_DELTA = "poison_delta"
    TARGET_LEGAL = "target_legal"
    ATTACKER_LEGAL = "attacker_legal"
    BLOCKER_LEGAL = "blocker_legal"
    MIN_BLOCKERS = "min_blockers"
    # ── gen-3's outputs (root spec § 11.2, § 11.4), appended ──
    COPIED = "copied"
    SPELL_COPIES = "spell_copies"
    TARGETS_CHANGED = "targets_changed"
    DESIGNATIONS_GAINED = "designations_gained"
    DESIGNATIONS_LOST = "designations_lost"
    CLASS_LEVELS_GAINED = "class_levels_gained"
    DOOR_UNLOCKED = "door_unlocked"
    PAIRED = "paired"
    PROTECTOR_CHANGED = "protector_changed"
    MERGED = "merged"
    FACE_AFTER = "face_after"
    REMOVED_FROM_COMBAT = "removed_from_combat"
    BECAME_BLOCKED = "became_blocked"
    ENTERED_IN_COMBAT = "entered_in_combat"
    SUBTYPES_GAINED = "subtypes_gained"
    SUBTYPES_LOST = "subtypes_lost"
    SUPERTYPES_GAINED = "supertypes_gained"
    SUPERTYPES_LOST = "supertypes_lost"
    ABILITIES_GAINED = "abilities_gained"
    ABILITIES_LOST = "abilities_lost"
    TEXT_CHANGED = "text_changed"
    BASE_POWER_DELTA = "base_power_delta"
    BASE_TOUGHNESS_DELTA = "base_toughness_delta"
    REGENERATED = "regenerated"
    DAMAGE_PREVENTED = "damage_prevented"
    BECAME_MONARCH = "became_monarch"
    TOOK_INITIATIVE = "took_initiative"
    GAINED_CITY_BLESSING = "gained_city_blessing"
    VENTURED = "ventured"
    COMPLETED_DUNGEON = "completed_dungeon"
    SPEED_GAINED = "speed_gained"
    RAD_DELTA = "rad_delta"
    ENERGY_DELTA = "energy_delta"
    ATTACK_TARGET_LEGAL = "attack_target_legal"
    COMBAT_REQUIREMENT = "combat_requirement"


class FieldGroup(StrEnum):
    """When a field starts training: the sparse group (FR-082) waits for the
    curriculum epoch."""

    DENSE = "dense"
    SPARSE = "sparse"


class FieldScope(StrEnum):
    """Which kind of entity a field describes, and so where its silent value applies."""

    PERMANENT = "permanent"
    PLAYER = "player"
    #: The legality bits, which only a payload's own marks ever set.
    LEGALITY = "legality"
    #: Cards and players both (``damage_prevented``).
    ENTITY = "entity"

    def admits(self, scope: FieldScope) -> bool:
        """Whether an entity of ``scope`` may carry a value written to this
        field: the legality bits, which a payload's marks set on a card or a
        player alike, are scoped by their writer."""
        return self is FieldScope.LEGALITY or self.covers(scope)

    def covers(self, scope: FieldScope) -> bool:
        """Whether an entity of ``scope`` takes this field's silent value."""
        return scope is self or (
            self is FieldScope.ENTITY and scope in (FieldScope.PERMANENT, FieldScope.PLAYER)
        )


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One output field of the per-entity head."""

    name: str
    type: FieldType
    scope: FieldScope
    #: A categorical field's classes or a multi-binary field's members, in the
    #: head's column order; empty for the scalar types.
    classes: tuple[str, ...] = ()
    group: FieldGroup = FieldGroup.DENSE
    #: Sampling classes whose records carry a target for this field.
    supervised_by: frozenset[SamplingClass] = field(default_factory=lambda: _EFFECTFUL)
    #: The value an affected entity of ``scope`` takes when a record of a
    #: supervising class names no change to the field; every member of a
    #: multi-binary field. None for a field only a written value supervises.
    silent: float | None = None
    #: Whether the field trains only where the entity was affected (an
    #: affected-only field). The legality outputs do not (root spec § 11.4):
    #: an entity can be a legal target that nothing affected, and a
    #: playability record does not train the affected output at all.
    affected_only: bool = True
    #: The supervising classes whose records give the silent value: every one
    #: but a cost half, which supervises only what its payment wrote.
    silent_by: frozenset[SamplingClass] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # The type carries the field's width and target shape, so a spec that
        # names no type would fail far from where it was written.
        if not isinstance(self.type, FieldType):
            raise ValueError(f"unhandled field type {self.type}")
        object.__setattr__(self, "silent_by", self.supervised_by - _COST_HALVES)

    @property
    def arity(self) -> int:
        return len(self.classes) or 1

    @property
    def width(self) -> int:
        return self.type.width(self.arity)

    def supervised_value(
        self, written: Mapping[str, object], unknown: frozenset[str] | set[str],
        *, record_class: SamplingClass, scope: FieldScope,
    ):
        """This field's target for one affected entity, or None where it is absent.

        ``written`` holds what the record set; ``unknown`` the fields it
        declares it cannot say, which no silent value overrides. An entity of
        another scope takes nothing, written or silent (a player's damage is
        its ``life_delta`` and ``poison_delta``).
        """
        if not self.scope.admits(scope):
            return None
        value = written.get(self.name)
        if value is not None:
            return value
        if not self._takes_silent(unknown, record_class, scope):
            return None
        if self.type.per_member:
            return [self.silent] * self.arity
        return self.silent

    def _takes_silent(
        self, unknown: frozenset[str] | set[str], record_class: SamplingClass,
        scope: FieldScope,
    ) -> bool:
        """Whether an entity of ``scope`` in a ``record_class`` record takes
        this field's silent value."""
        if self.silent is None or self.name in unknown:
            return False
        return self.scope.covers(scope) and record_class in self.silent_by


#: The counter type every counter type the layout does not list is read
#: under, the last class of :data:`COUNTER_LADDER`.
OTHER_COUNTER = "OTHER"


#: The counter types the counter ladder splits a change over (root spec
#: § 11.3): every named counter Forge defines, then :data:`OTHER_COUNTER`. A
#: keyword counter has no class of its own; what it grants reaches
#: ``keywords_gained`` through the keyword change it makes, and its count
#: lands in :data:`OTHER_COUNTER` with every type this list lacks.
OUTPUT_COUNTER_TYPES: tuple[str, ...] = NAMED_COUNTERS


@dataclass(frozen=True)
class Ladder:
    """Three per-entity fields predicting one amount that divides among
    classes, each trained only where the one before it fires: whether it
    changed (``changed``, a binary with a silent 0), by how much in all,
    signed (``total``), and how that total divides among the classes
    (``split``, a softmax). A unit of the amount has exactly one class, as a
    mana has one colour and a counter one type. The rule map's per-class
    outputs (``mana_delta_w``) are its readings, no fields of their own."""

    changed: str
    total: str
    split: str
    classes: tuple[str, ...]
    #: A reading's name is this prefix and its class, lower case.
    reading_prefix: str

    @property
    def fields(self) -> tuple[str, str, str]:
        return (self.changed, self.total, self.split)

    def reading(self, cls: str) -> str:
        """The output name one class's change is read under."""
        return f"{self.reading_prefix}{cls.lower().replace(' ', '_')}"

    def readings(self) -> dict[str, int]:
        """``reading -> its class's index``."""
        return {self.reading(cls): i for i, cls in enumerate(self.classes)}


#: A player's mana pool change, split over the colours.
MANA_LADDER = Ladder(
    HeadField.MANA_CHANGED, HeadField.MANA_DELTA, HeadField.MANA_SPLIT,
    classes=COLORS, reading_prefix="mana_delta_",
)
#: A permanent's counter change, split over the counter types: nearly every
#: change moves one type, and a term per type gave each rare type a
#: denominator of its own, clamped at ``--deviance-floor``.
COUNTER_LADDER = Ladder(
    HeadField.COUNTERS_CHANGED, HeadField.COUNTERS_DELTA, HeadField.COUNTERS_SPLIT,
    classes=(*OUTPUT_COUNTER_TYPES, OTHER_COUNTER), reading_prefix="counters_delta_",
)
LADDERS: tuple[Ladder, ...] = (MANA_LADDER, COUNTER_LADDER)
#: ``reading -> (its ladder, its class's index)``, for every ladder.
READINGS: dict[str, tuple[Ladder, int]] = {
    name: (ladder, index) for ladder in LADDERS for name, index in ladder.readings().items()
}

_COUNTER_CLASSES = {cls: i for i, cls in enumerate(COUNTER_LADDER.classes)}


def counter_class(raw: str) -> int:
    """The index in :data:`COUNTER_LADDER`'s classes a change of counter type
    ``raw``, in any spelling Forge writes, is split under: its own, or
    :data:`OTHER_COUNTER`'s for a type the layout does not list."""
    counter = normalize_counter_type(raw)
    return _COUNTER_CLASSES.get(counter, _COUNTER_CLASSES[OTHER_COUNTER])


def counter_reading(counter_type: str) -> str:
    """The output one counter type's change is read under (``counters_delta_p1p1``)."""
    return COUNTER_LADDER.reading(counter_type)


def output_fields(output: str) -> tuple[str, ...]:
    """The per-entity fields an output name trains and reads: a reading's
    ladder, or the output itself."""
    found = READINGS.get(output)
    return found[0].fields if found else (output,)


def _ladder_fields(ladder: Ladder, scope: FieldScope, **settings) -> tuple[FieldSpec, ...]:
    """A ladder's three fields: ``changed`` takes its silent 0 where the
    scope's fields do; the total and the split have no silent value, so they
    train only where the amount changed and the record wrote them."""
    return (
        FieldSpec(ladder.changed, FieldType.BINARY, scope, silent=0.0, **settings),
        FieldSpec(ladder.total, FieldType.SIGNED_DELTA, scope, **settings),
        FieldSpec(ladder.split, FieldType.SPLIT, scope, classes=ladder.classes, **settings),
    )


#: Decision records, which supervise ``target_legal``.
_DECISIONS = frozenset({SamplingClass.PLAYABILITY_DECISION})
#: Attackers and blockers records, which supervise the combat legality bits
#: and, on a declared anchor, its ``tap_state`` (root spec § 11.3).
_DECLARATIONS = frozenset({SamplingClass.PLAYABILITY_LEGALITY})


def _sparse(name: str, field_type: FieldType, scope: FieldScope, **settings) -> FieldSpec:
    """A field of the sparse group (FR-082): every gen-3 output but the
    legality bits is rare, and a head meeting it from step zero learns to
    answer zero for good."""
    return FieldSpec(name, field_type, scope, group=FieldGroup.SPARSE, **settings)


#: The per-entity head's full field list. Order is the head's output layout, so
#: appending is safe and reordering is not.
#:
#: A gen-3 field takes a silent value only where the collector writes the
#: event it reads for every occurrence in the records of its supervising
#: classes; a field whose event is missing or names no subject (``abilities_*``
#: on an Animate, a designation Forge sets without an event) trains only where
#: a record writes it, so a record that cannot say teaches no zero.
PER_ENTITY_FIELDS: tuple[FieldSpec, ...] = (
    # ── permanents and stack entities ──
    FieldSpec(HeadField.ZONE_OUTCOME, FieldType.CATEGORICAL, FieldScope.PERMANENT,
              classes=ZONE_OUTCOMES, supervised_by=_PAID,
              silent=float(ZONE_OUTCOMES.index(ZoneOutcome.STAYED))),
    FieldSpec(HeadField.TAP_STATE, FieldType.BINARY, FieldScope.PERMANENT,
              supervised_by=_PAID | _DECLARATIONS),
    FieldSpec(HeadField.DAMAGE_TAKEN, FieldType.COUNT, FieldScope.PERMANENT, silent=0.0),
    FieldSpec(HeadField.POWER_DELTA, FieldType.SIGNED_DELTA, FieldScope.PERMANENT,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.TOUGHNESS_DELTA, FieldType.SIGNED_DELTA, FieldScope.PERMANENT,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.PT_DURATION, FieldType.CATEGORICAL, FieldScope.PERMANENT,
              classes=DURATIONS, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS),
    *_ladder_fields(COUNTER_LADDER, FieldScope.PERMANENT,
                    group=FieldGroup.SPARSE, supervised_by=_PAID),
    FieldSpec(HeadField.TYPES_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=CARD_TYPES, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.TYPES_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=CARD_TYPES, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.COLORS_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=COLORS, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.COLORS_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=COLORS, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.TYPE_COLOR_DURATION, FieldType.CATEGORICAL, FieldScope.PERMANENT,
              classes=DURATIONS, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS),
    FieldSpec(HeadField.KEYWORDS_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=KEYWORDS_CHANGED, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.KEYWORDS_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
              classes=KEYWORDS_CHANGED, group=FieldGroup.SPARSE,
              supervised_by=_STATIC_CHANNELS, silent=0.0),
    FieldSpec(HeadField.CONTROL_CHANGE, FieldType.BINARY, FieldScope.PERMANENT,
              group=FieldGroup.SPARSE, silent=0.0),
    FieldSpec(HeadField.ATTACHED_TO_CHANGE, FieldType.BINARY, FieldScope.PERMANENT,
              group=FieldGroup.SPARSE, silent=0.0),
    # ── players ──
    FieldSpec(HeadField.LIFE_DELTA, FieldType.SIGNED_DELTA, FieldScope.PLAYER,
              supervised_by=_PAID, silent=0.0),
    FieldSpec(HeadField.CARDS_DRAWN, FieldType.COUNT, FieldScope.PLAYER, silent=0.0),
    FieldSpec(HeadField.CARDS_DISCARDED, FieldType.COUNT, FieldScope.PLAYER, silent=0.0),
    FieldSpec(HeadField.CARDS_MILLED, FieldType.COUNT, FieldScope.PLAYER, silent=0.0),
    FieldSpec(HeadField.LIBRARY_EVENTS, FieldType.MULTI_BINARY, FieldScope.PLAYER,
              classes=LIBRARY_EVENTS, silent=0.0),
    # Not in FR-077's player group, but gate 2's infect row needs it.
    FieldSpec(HeadField.POISON_DELTA, FieldType.SIGNED_DELTA, FieldScope.PLAYER, silent=0.0),
    *_ladder_fields(MANA_LADDER, FieldScope.PLAYER),
    # ── legality bits: only a payload's own marks set them, affected or not ──
    FieldSpec(HeadField.TARGET_LEGAL, FieldType.BINARY, FieldScope.LEGALITY,
              supervised_by=_DECISIONS, affected_only=False),
    FieldSpec(HeadField.ATTACKER_LEGAL, FieldType.BINARY, FieldScope.LEGALITY,
              supervised_by=_DECLARATIONS, affected_only=False),
    FieldSpec(HeadField.BLOCKER_LEGAL, FieldType.BINARY, FieldScope.LEGALITY,
              supervised_by=_DECLARATIONS, affected_only=False),
    FieldSpec(HeadField.MIN_BLOCKERS, FieldType.COUNT, FieldScope.LEGALITY,
              supervised_by=_DECLARATIONS, affected_only=False),
    # ── gen-3: stack objects and cards (root spec § 11.2) ──
    _sparse(HeadField.COPIED, FieldType.BINARY, FieldScope.PERMANENT, silent=0.0),
    _sparse(HeadField.SPELL_COPIES, FieldType.COUNT, FieldScope.PERMANENT, silent=0.0),
    _sparse(HeadField.TARGETS_CHANGED, FieldType.BINARY, FieldScope.PERMANENT, silent=0.0),
    _sparse(HeadField.DESIGNATIONS_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=DESIGNATIONS_CHANGED),
    _sparse(HeadField.DESIGNATIONS_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=DESIGNATIONS_CHANGED),
    # Class levels, soulbond pairs and merges come only from their own APIs
    # (ClassLevelUp, Bond, Mutate), each a clause rule, so an effect half
    # that names none of them did none.
    _sparse(HeadField.CLASS_LEVELS_GAINED, FieldType.COUNT, FieldScope.PERMANENT,
            supervised_by=_EFFECT_HALVES, silent=0.0),
    # No silent value yet: a Room spell's entry unlocks the door cast without
    # an UnlockDoor clause, and the gen-3 round's collector wrote no
    # door_unlocked for it. The silent 0 waits for a corpus collected wholly
    # by the fixed collector (gen 4).
    _sparse(HeadField.DOOR_UNLOCKED, FieldType.BINARY, FieldScope.PERMANENT),
    _sparse(HeadField.PAIRED, FieldType.BINARY, FieldScope.PERMANENT,
            supervised_by=_EFFECT_HALVES, silent=0.0),
    _sparse(HeadField.PROTECTOR_CHANGED, FieldType.BINARY, FieldScope.PERMANENT),
    _sparse(HeadField.MERGED, FieldType.BINARY, FieldScope.PERMANENT,
            supervised_by=_EFFECT_HALVES, silent=0.0),
    _sparse(HeadField.FACE_AFTER, FieldType.CATEGORICAL, FieldScope.PERMANENT,
            classes=FACE_STATES),
    _sparse(HeadField.REMOVED_FROM_COMBAT, FieldType.BINARY, FieldScope.PERMANENT, silent=0.0),
    # No silent value for either yet: the gen-3 round's collector wrote no
    # became_blocked for an attacker a creature put onto the battlefield
    # blocking or a Block blocked, and no entered_attacking/entered_blocking
    # for combatants Dig, DigUntil, Meld, ChangeCombatants, Block or a sneak
    # cast added. The silent 0 waits for a corpus collected wholly by the
    # fixed collector (gen 4).
    _sparse(HeadField.BECAME_BLOCKED, FieldType.BINARY, FieldScope.PERMANENT),
    _sparse(HeadField.ENTERED_IN_COMBAT, FieldType.BINARY, FieldScope.PERMANENT),
    _sparse(HeadField.SUBTYPES_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=SUBTYPES_CHANGED, supervised_by=_STATIC_CHANNELS, silent=0.0),
    _sparse(HeadField.SUBTYPES_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=SUBTYPES_CHANGED, supervised_by=_STATIC_CHANNELS, silent=0.0),
    _sparse(HeadField.SUPERTYPES_GAINED, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=SUPERTYPES, supervised_by=_STATIC_CHANNELS, silent=0.0),
    _sparse(HeadField.SUPERTYPES_LOST, FieldType.MULTI_BINARY, FieldScope.PERMANENT,
            classes=SUPERTYPES, supervised_by=_STATIC_CHANNELS, silent=0.0),
    # A contribution names every ability its static grants or takes, so a
    # continuous record that names none changed none. A resolution's silence
    # says nothing: an Animate of its own source names no subject.
    _sparse(HeadField.ABILITIES_GAINED, FieldType.COUNT, FieldScope.PERMANENT,
            supervised_by=_CONTINUOUS, silent=0.0),
    _sparse(HeadField.ABILITIES_LOST, FieldType.BINARY, FieldScope.PERMANENT,
            supervised_by=_CONTINUOUS, silent=0.0),
    _sparse(HeadField.TEXT_CHANGED, FieldType.BINARY, FieldScope.PERMANENT, silent=0.0),
    _sparse(HeadField.BASE_POWER_DELTA, FieldType.SIGNED_DELTA, FieldScope.PERMANENT,
            supervised_by=_STATIC_CHANNELS),
    _sparse(HeadField.BASE_TOUGHNESS_DELTA, FieldType.SIGNED_DELTA, FieldScope.PERMANENT,
            supervised_by=_STATIC_CHANNELS),
    _sparse(HeadField.REGENERATED, FieldType.BINARY, FieldScope.PERMANENT, silent=0.0),
    _sparse(HeadField.DAMAGE_PREVENTED, FieldType.COUNT, FieldScope.ENTITY, silent=0.0),
    # ── gen-3: players ──
    _sparse(HeadField.BECAME_MONARCH, FieldType.BINARY, FieldScope.PLAYER, silent=0.0),
    _sparse(HeadField.TOOK_INITIATIVE, FieldType.BINARY, FieldScope.PLAYER, silent=0.0),
    # The blessing and a completed dungeon are read off every change of a
    # player's command zone.
    _sparse(HeadField.GAINED_CITY_BLESSING, FieldType.BINARY, FieldScope.PLAYER,
            supervised_by=_EFFECT_HALVES, silent=0.0),
    _sparse(HeadField.VENTURED, FieldType.BINARY, FieldScope.PLAYER, silent=0.0),
    _sparse(HeadField.COMPLETED_DUNGEON, FieldType.BINARY, FieldScope.PLAYER,
            supervised_by=_EFFECT_HALVES, silent=0.0),
    _sparse(HeadField.SPEED_GAINED, FieldType.COUNT, FieldScope.PLAYER, silent=0.0),
    _sparse(HeadField.RAD_DELTA, FieldType.SIGNED_DELTA, FieldScope.PLAYER, silent=0.0),
    _sparse(HeadField.ENERGY_DELTA, FieldType.SIGNED_DELTA, FieldScope.PLAYER, silent=0.0),
    # ── gen-3: legality (root spec § 11.4) ──
    FieldSpec(HeadField.ATTACK_TARGET_LEGAL, FieldType.BINARY, FieldScope.LEGALITY,
              supervised_by=_DECLARATIONS, affected_only=False),
    FieldSpec(HeadField.COMBAT_REQUIREMENT, FieldType.BINARY, FieldScope.LEGALITY,
              supervised_by=_DECLARATIONS, affected_only=False),
)


def _field_slices() -> tuple[dict[str, tuple[int, int]], int]:
    """Every field's slice in head order, and the vector's width."""
    slices: dict[str, tuple[int, int]] = {}
    offset = 1  # index 0 is the affected output
    for spec in PER_ENTITY_FIELDS:
        slices[spec.name] = (offset, offset + spec.width)
        offset += spec.width
    return slices, offset


#: ``{field name: (start, end)}`` into the per-entity head's output vector.
FIELD_SLICES, PER_ENTITY_WIDTH = _field_slices()
AFFECTED_INDEX = 0

FIELDS_BY_NAME: dict[str, FieldSpec] = {s.name: s for s in PER_ENTITY_FIELDS}

#: The affected output's name among the per-entity head's loss terms.
AFFECTED_TERM = "affected"
#: The per-entity head's loss terms in the order a per-term vector holds them:
#: the affected output, then every field in head order.
PER_ENTITY_TERMS: tuple[str, ...] = (AFFECTED_TERM, *(str(s.name) for s in PER_ENTITY_FIELDS))


def _dispersed_fields() -> tuple[str, ...]:
    return tuple(str(s.name) for s in PER_ENTITY_FIELDS if s.type.has_magnitude)


#: The per-entity fields a negative binomial scores, each with a learned
#: log-dispersion, in head order (FR-063).
DISPERSED_FIELDS: tuple[str, ...] = _dispersed_fields()


def _dispersion_index() -> dict[str, int]:
    return {name: i for i, name in enumerate(DISPERSED_FIELDS)}


DISPERSION_INDEX: dict[str, int] = _dispersion_index()

#: Created-objects head (FR-078): K group slots plus one overflow flag.
CREATED_OBJECT_SLOTS = 4


class CreatedKind(StrEnum):
    """What a created-objects group is (root spec § 11.3), in column order."""

    TOKEN = "token"
    #: An effect object Forge builds in the command zone for a lasting effect.
    EFFECT = "effect"


CREATED_KINDS: tuple[str, ...] = tuple(kind.value for kind in CreatedKind)


class CreatedSlot:
    """Offsets within one created-objects slot: the two flags, the magnitudes
    (count, power, toughness, how many subtypes and keywords, then counters
    per type), the binaries, then the subtype and keyword splits."""

    PRESENT = 0
    SCRIPTED = 1
    COUNT = 2
    POWER = 3
    TOUGHNESS = 4
    #: How many subtypes the group's objects have, and how many keywords:
    #: each list's total, which its split divides.
    SUBTYPE_COUNT = 5
    KEYWORD_COUNT = 6
    #: One count per :data:`COUNTER_TYPES` member, then every other type.
    COUNTERS = 7
    OTHER_CONTROLLER = COUNTERS + len(COUNTER_TYPES) + 1
    KIND = OTHER_CONTROLLER + 1
    TYPES = KIND + len(CREATED_KINDS)
    SUBTYPES = TYPES + len(CARD_TYPES)
    KEYWORDS = SUBTYPES + len(SUBTYPES_CHANGED)


CREATED_SLOT_WIDTH = CreatedSlot.KEYWORDS + len(KEYWORDS_CHANGED)
CREATED_OBJECTS_WIDTH = CREATED_OBJECT_SLOTS * CREATED_SLOT_WIDTH + 1

def _created_slot_columns() -> tuple[str, ...]:
    return (
        "present", "scripted", "count", "power", "toughness", "subtype_count", "keyword_count",
        *(f"counters_{name.lower()}" for name in COUNTER_TYPES), "counters_other",
        "other_controller",
        *(f"kind_{kind}" for kind in CREATED_KINDS),
        *(f"type_{name}" for name in CARD_TYPES),
        *(f"subtype_{name}" for name in SUBTYPES_CHANGED),
        *(f"keyword_{name}" for name in KEYWORDS_CHANGED),
    )


#: A slot's columns by name, in :class:`CreatedSlot` order, the same over every slot.
CREATED_SLOT_COLUMNS: tuple[str, ...] = _created_slot_columns()


class CreatedTerm(StrEnum):
    """The created-objects head's loss terms, in the order a per-term vector
    holds them: one per list of a slot's columns, as a per-entity multi-binary
    field is one term over its members, then the overflow flag."""

    PRESENT = "present"
    SCRIPTED = "scripted"
    COUNT = "count"
    POWER = "power"
    TOUGHNESS = "toughness"
    SUBTYPE_COUNT = "subtype_count"
    KEYWORD_COUNT = "keyword_count"
    COUNTERS = "counters"
    OTHER_CONTROLLER = "other_controller"
    KIND = "kind"
    TYPES = "types"
    SUBTYPES = "subtypes"
    KEYWORDS = "keywords"
    #: After the slots: more groups than slots were created.
    OVERFLOW = "overflow"


def _created_term_columns() -> dict[CreatedTerm, slice]:
    starts = (
        (CreatedTerm.PRESENT, CreatedSlot.PRESENT), (CreatedTerm.SCRIPTED, CreatedSlot.SCRIPTED),
        (CreatedTerm.COUNT, CreatedSlot.COUNT), (CreatedTerm.POWER, CreatedSlot.POWER),
        (CreatedTerm.TOUGHNESS, CreatedSlot.TOUGHNESS),
        (CreatedTerm.SUBTYPE_COUNT, CreatedSlot.SUBTYPE_COUNT),
        (CreatedTerm.KEYWORD_COUNT, CreatedSlot.KEYWORD_COUNT),
        (CreatedTerm.COUNTERS, CreatedSlot.COUNTERS),
        (CreatedTerm.OTHER_CONTROLLER, CreatedSlot.OTHER_CONTROLLER),
        (CreatedTerm.KIND, CreatedSlot.KIND), (CreatedTerm.TYPES, CreatedSlot.TYPES),
        (CreatedTerm.SUBTYPES, CreatedSlot.SUBTYPES), (CreatedTerm.KEYWORDS, CreatedSlot.KEYWORDS),
    )
    ends = (*(start for _, start in starts[1:]), CREATED_SLOT_WIDTH)
    return {term: slice(start, end) for (term, start), end in zip(starts, ends, strict=True)}


#: Each slot term's columns within a slot: a term sums them over every slot.
CREATED_TERM_COLUMNS: dict[CreatedTerm, slice] = _created_term_columns()
#: The overflow flag's name, its term after the slot terms.
CREATED_OVERFLOW = CreatedTerm.OVERFLOW.value
#: The created-objects head's loss terms by name, in :class:`CreatedTerm` order.
CREATED_TERMS: tuple[str, ...] = tuple(term.value for term in CreatedTerm)
#: A slot's magnitude columns, scored by a negative binomial: count, power,
#: toughness, how many subtypes and keywords, and the counters.
CREATED_MAGNITUDES = slice(CreatedSlot.COUNT, CreatedSlot.OTHER_CONTROLLER)
#: Their names, one learned log-dispersion each, shared over the slots.
CREATED_DISPERSED: tuple[str, ...] = CREATED_SLOT_COLUMNS[CREATED_MAGNITUDES]
#: A slot's yes-or-no columns: the controller, the kind and the card types.
CREATED_BINARIES = slice(CreatedSlot.OTHER_CONTROLLER, CreatedSlot.SUBTYPES)
#: A slot's splits, each a softmax over its list scored by ``-Σ count · log
#: share`` (``FieldType.SPLIT``): how the group's subtypes, and its
#: keywords, divide among the list. The count column before each says how
#: many, so a reading takes that many of the largest shares; a group with
#: none trains its split nothing.
CREATED_SPLITS: tuple[slice, ...] = (
    CREATED_TERM_COLUMNS[CreatedTerm.SUBTYPES], CREATED_TERM_COLUMNS[CreatedTerm.KEYWORDS],
)


@dataclass(frozen=True, slots=True)
class RecordField:
    """One output of a head with one row per record (the verdict and global
    heads): a field type, its classes, and its members, a member repeating
    the type over its own columns (one signed delta per mana symbol).

    A target holds one value per member (one, without members); a categorical's
    is a class index. Members share one mask column: they are supervised together.
    """

    name: str
    type: FieldType
    classes: tuple[str, ...] = ()
    members: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.type is FieldType.MULTI_BINARY:
            raise ValueError(f"{self.name}: a record field spells a multi-binary as members")

    @property
    def arity(self) -> int:
        return len(self.classes) or 1

    @property
    def count(self) -> int:
        """Target columns: one per member, else one."""
        return len(self.members) or 1

    @property
    def width(self) -> int:
        return self.type.width(self.arity) * self.count


class RecordHeadLayout:
    """A per-record head's fields, their output slices and target columns."""

    def __init__(self, fields: tuple[RecordField, ...]) -> None:
        self.fields = fields
        self.slices: dict[str, tuple[int, int]] = {}
        self.target_slices: dict[str, tuple[int, int]] = {}
        self.index: dict[str, int] = {}
        output = target = 0
        for position, spec in enumerate(fields):
            self.slices[spec.name] = (output, output + spec.width)
            self.target_slices[spec.name] = (target, target + spec.count)
            self.index[spec.name] = position
            output += spec.width
            target += spec.count
        self.width = output
        self.target_width = target
        self.by_name: dict[str, RecordField] = {spec.name: spec for spec in fields}
        #: The fields a negative binomial scores, one learned log-dispersion
        #: each, shared by its members.
        self.dispersed: tuple[str, ...] = tuple(
            str(spec.name) for spec in fields if spec.type.has_magnitude
        )
        self.dispersion_index: dict[str, int] = {
            name: i for i, name in enumerate(self.dispersed)
        }
        #: Field names in head order: a per-term vector's order.
        self.terms: tuple[str, ...] = tuple(str(spec.name) for spec in fields)

    def blank(self) -> tuple[list[float], list[bool]]:
        """An all-unsupervised target row and its per-field mask."""
        return [0.0] * self.target_width, [False] * len(self.fields)

    def put(self, row: tuple[list[float], list[bool]], name: str, value) -> None:
        """Supervise ``name`` with ``value``, one number per member."""
        values, mask = row
        start, end = self.target_slices[name]
        given = list(value) if isinstance(value, (list, tuple)) else [value]
        if len(given) != end - start:
            raise ValueError(f"{name} takes {end - start} values, not {len(given)}")
        values[start:end] = [float(item) for item in given]
        mask[self.index[name]] = True


class VerdictField(StrEnum):
    """The verdict head's outputs at ``[ACT]`` (FR-079, root spec § 11.2, § 11.5)."""

    CAN_PLAY = "can_play"
    AFFORDABLE = "affordable"
    HAS_LEGAL_TARGET = "has_legal_target"
    MANA_PAID = "mana_paid"
    TRIGGER_FIRED = "trigger_fired"
    TIMING = "timing"
    FAILED_CHECKS = "failed_checks"
    COST_ADJUSTMENT = "cost_adjustment"
    RESOLUTION_OUTCOME = "resolution_outcome"
    EFFECTS_CREATED = "effects_created"
    REPLACEMENT_RESULT = "replacement_result"


#: The decision record's three verdict bits, the verdict head's first columns.
VERDICT_BITS: tuple[str, ...] = (
    VerdictField.CAN_PLAY.value, VerdictField.AFFORDABLE.value,
    VerdictField.HAS_LEGAL_TARGET.value,
)
#: One column per check a candidate can fail, in :class:`PlayabilityCheck`
#: order, ``script_restriction`` and ``land_play_limit`` included.
FAILED_CHECKS: tuple[str, ...] = tuple(check.value for check in PlayabilityCheck)


def _resolution_outcomes() -> tuple[str, ...]:
    return tuple(
        outcome.value for outcome in ResolutionOutcome
        if outcome is not ResolutionOutcome.COUNTERED)


#: The effect half's outcomes (FR-052, root § 11.2): ``countered`` is no class,
#: a countered item writing no effect half.
RESOLUTION_OUTCOMES: tuple[str, ...] = _resolution_outcomes()
REPLACEMENT_RESULTS: tuple[str, ...] = tuple(result.value for result in RewriteResult)

VERDICT_LAYOUT = RecordHeadLayout((
    *(RecordField(bit, FieldType.BINARY) for bit in VERDICT_BITS),
    RecordField(VerdictField.MANA_PAID, FieldType.COUNT, members=COLORS),
    RecordField(VerdictField.TRIGGER_FIRED, FieldType.BINARY),
    RecordField(VerdictField.TIMING, FieldType.BINARY),
    RecordField(VerdictField.FAILED_CHECKS, FieldType.BINARY, members=FAILED_CHECKS),
    RecordField(VerdictField.COST_ADJUSTMENT, FieldType.SIGNED_DELTA, members=MANA_SYMBOLS),
    RecordField(VerdictField.RESOLUTION_OUTCOME, FieldType.CATEGORICAL,
                classes=RESOLUTION_OUTCOMES),
    RecordField(VerdictField.EFFECTS_CREATED, FieldType.COUNT),
    RecordField(VerdictField.REPLACEMENT_RESULT, FieldType.CATEGORICAL,
                classes=REPLACEMENT_RESULTS),
))
VERDICT_WIDTH = VERDICT_LAYOUT.width


class GlobalField(StrEnum):
    """The global head's outputs at ``[GLOBAL]``: what belongs to no card or
    player (root spec § 11.1, § 11.2)."""

    TURN_STRUCTURE_CHANGE = "turn_structure_change"
    DAY_NIGHT_CHANGE = "day_night_change"


#: ``turn_structure_change``'s members, each a count.
TURN_STRUCTURE_CHANGES: tuple[str, ...] = (
    "extra_turns", "turns_skipped", "extra_phases", "phases_skipped",
)


class DayNightChange(StrEnum):
    BECAME_DAY = "became_day"
    BECAME_NIGHT = "became_night"
    UNCHANGED = "unchanged"


DAY_NIGHT_CHANGES: tuple[str, ...] = tuple(change.value for change in DayNightChange)

GLOBAL_LAYOUT = RecordHeadLayout((
    RecordField(GlobalField.TURN_STRUCTURE_CHANGE, FieldType.COUNT,
                members=TURN_STRUCTURE_CHANGES),
    RecordField(GlobalField.DAY_NIGHT_CHANGE, FieldType.CATEGORICAL,
                classes=DAY_NIGHT_CHANGES),
))
GLOBAL_WIDTH = GLOBAL_LAYOUT.width


def _value_slices() -> tuple[dict[str, tuple[int, int]], int]:
    """Every value target's slice, and the offset the next block starts at."""
    slices: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, field_type in VALUE_TARGETS:
        slices[name] = (offset, offset + field_type.width(1))
        offset += field_type.width(1)
    return slices, offset


#: ``target -> (start, end)`` into the value head's output (FR-058), each
#: target as wide as a per-entity field of its type.
VALUE_SLICES, _value_end = _value_slices()

#: Steps of the at-least targets (FR-058b): whether each stated amount is at
#: least k for k = 1 … 40, the board's thermometer length, which pushes ``e``
#: to carry amounts in the code the board side carries.
AT_LEAST_STEPS = THERMOMETER_STEPS


def _at_least_slices(offset: int) -> tuple[dict[str, tuple[int, int]], int]:
    """Every at-least block from ``offset`` on, and the head's width."""
    slices: dict[str, tuple[int, int]] = {}
    for name, field_type in VALUE_TARGETS:
        if field_type.has_magnitude:
            slices[name] = (offset, offset + AT_LEAST_STEPS)
            offset += AT_LEAST_STEPS
    return slices, offset


#: ``amount target -> (start, end)`` of its at-least block, after every
#: :data:`VALUE_SLICES` block so the earlier layout of the head is a prefix.
AT_LEAST_SLICES, VALUE_WIDTH = _at_least_slices(_value_end)


def _value_dispersed() -> tuple[str, ...]:
    return tuple(name for name, field_type in VALUE_TARGETS if field_type.has_magnitude)


#: The value head's targets a negative binomial scores, one learned
#: log-dispersion each.
VALUE_DISPERSED: tuple[str, ...] = _value_dispersed()


def active_fields(
    present_classes: frozenset[str], *, sparse: bool,
) -> tuple[FieldSpec, ...]:
    """Fields that contribute loss right now: supervised by a class present
    (FR-085), and sparse ones only once ``sparse`` is on, since a head that
    meets them from step zero learns to output zero for good (FR-082)."""
    return tuple(
        spec for spec in PER_ENTITY_FIELDS
        if spec.supervised_by & present_classes
        and (spec.group is FieldGroup.DENSE or sparse)
    )
