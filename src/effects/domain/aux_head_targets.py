"""What the ``[ACT]`` and ``[GLOBAL]`` heads train on (FR-060a).

The per-entity targets (:mod:`effects.domain.effect_targets`) say what
happened to each entity; these say what the acting line's verdict was, which
objects it created and what it did to the game's turn structure, one row per
record rather than per entity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from effects.domain.effect_targets import keyword_index
from effects.domain.event_schema import EventType
from effects.domain.input_vocabularies import CARD_TYPES, MANA_SYMBOLS, vocabulary_slot
from effects.domain.output_layout import (
    COUNTER_TYPES,
    CREATED_KINDS,
    CREATED_OBJECT_SLOTS,
    CREATED_OBJECTS_WIDTH,
    CREATED_SLOT_WIDTH,
    CREATED_TERM_COLUMNS,
    DAY_NIGHT_CHANGES,
    FAILED_CHECKS,
    GLOBAL_LAYOUT,
    REPLACEMENT_RESULTS,
    RESOLUTION_OUTCOMES,
    VERDICT_BITS,
    VERDICT_LAYOUT,
    CreatedKind,
    CreatedSlot,
    CreatedTerm,
    DayNightChange,
    GlobalField,
    VerdictField,
)
from effects.domain.output_list_survey import subtypes_of, type_tokens
from effects.domain.output_vocabularies import SUBTYPES_CHANGED
from effects.domain.provenance import TraitKind
from effects.domain.records import (
    ActivationPayload,
    Candidate,
    EffectRecord,
    PlayabilityDecisionPayload,
    ResolutionPayload,
    RewritePayload,
    TriggerPayload,
    events_of,
)
from effects.domain.state_snapshot import COLORS, Zone

#: The id of a record's delayed-trigger group: an event type's name, which
#: no Forge layer set (a continuous effect group's id) is spelt as.
_DELAYED_TRIGGERS = EventType.DELAYED_TRIGGER_CREATED.value

#: A record head's targets: one value per target column, one flag per field.
HeadRow = tuple[list[float], list[bool]]

#: The events a resolution's ``effects_created`` counts.
_EFFECT_OBJECTS = frozenset({
    EventType.CONTINUOUS_EFFECT_CREATED, EventType.DELAYED_TRIGGER_CREATED,
})


def verdict_targets(record: EffectRecord) -> HeadRow | None:
    """The verdict head's targets at ``[ACT]`` and which fields this record sets.

    A ``decision`` record sets its candidate's verdict bits, timing, failed
    checks and cost adjustment; a cost half the mana it paid by colour; an
    effect half the effect objects and delayed triggers it created and the
    stack item's resolution outcome (FR-052: supervised on effect halves
    only, a cost half carrying none); a ``rewrite`` record the
    replacement's result; a
    ``trigger`` record whether it fired. Every other field is masked out,
    since a cost half is no evidence of playability.
    """
    row = VERDICT_LAYOUT.blank()
    match record.payload:
        case PlayabilityDecisionPayload(candidates=(candidate, *_)):
            _decision_verdict(record, candidate, row)
        case ActivationPayload(costs=costs):
            paid = costs.mana_by_color
            VERDICT_LAYOUT.put(row, VerdictField.MANA_PAID,
                               [float(paid.get(color, 0)) for color in COLORS])
        case ResolutionPayload(outcome=outcome):
            _resolution_verdict(record, outcome, row)
        case RewritePayload(result=result) if result is not None:
            VERDICT_LAYOUT.put(row, VerdictField.REPLACEMENT_RESULT,
                               REPLACEMENT_RESULTS.index(result))
        case TriggerPayload(fired=fired):
            VERDICT_LAYOUT.put(row, VerdictField.TRIGGER_FIRED, 1.0 if fired else 0.0)
        case _:
            return None
    return row


def _resolution_verdict(record: EffectRecord, outcome, row: HeadRow) -> None:
    created = sum(1 for event in events_of(record) if event.type in _EFFECT_OBJECTS)
    VERDICT_LAYOUT.put(row, VerdictField.EFFECTS_CREATED, created)
    if outcome in RESOLUTION_OUTCOMES:
        VERDICT_LAYOUT.put(row, VerdictField.RESOLUTION_OUTCOME,
                           RESOLUTION_OUTCOMES.index(outcome))


def _decision_verdict(record: EffectRecord, candidate: Candidate, row: HeadRow) -> None:
    for bit, value in zip(
        VERDICT_BITS, (candidate.can_play, candidate.affordable, candidate.has_legal_target),
    ):
        VERDICT_LAYOUT.put(row, bit, 1.0 if value else 0.0)
    if candidate.timing is not None:
        VERDICT_LAYOUT.put(row, VerdictField.TIMING, 1.0 if candidate.timing else 0.0)
    if candidate.failed_checks is not None:
        failed = {check.check for check in candidate.failed_checks}
        VERDICT_LAYOUT.put(row, VerdictField.FAILED_CHECKS,
                           [1.0 if check in failed else 0.0 for check in FAILED_CHECKS])
    adjustment = cost_adjustment(record, candidate)
    if adjustment is not None:
        VERDICT_LAYOUT.put(row, VerdictField.COST_ADJUSTMENT, adjustment)


_SYMBOL = re.compile(r"\{([^}]*)\}")


def mana_symbols(cost: str) -> dict[str, int] | None:
    """A Forge mana cost string (``{2}{R}``, ``{W/U}{X}``) as symbol counts in
    the snapshot's ``mana_cost`` spelling; None where it holds a symbol the
    layout does not list."""
    counts: dict[str, int] = {}
    for symbol in _SYMBOL.findall(cost):
        if not _count_symbol(counts, symbol.strip().upper()):
            return None
    return counts


def _count_symbol(counts: dict[str, int], symbol: str) -> bool:
    """Add one upper-cased symbol to ``counts``; False where the layout does
    not list it."""
    if symbol.isdigit():
        if int(symbol):
            counts["generic"] = counts.get("generic", 0) + int(symbol)
        return True
    if symbol not in MANA_SYMBOLS:
        return False
    counts[symbol] = counts.get(symbol, 0) + 1
    return True


def cost_adjustment(record: EffectRecord, candidate: Candidate) -> list[float] | None:
    """The cost Forge would charge for a spell, less its printed cost, per
    mana symbol kind (root spec § 11.2); None where the record cannot say:
    a land play, an ability or alternative cost (whose printed cost is not
    the card's), a face not up, or a cost or card the layout cannot spell."""
    key = _cast_key(candidate)
    if key is None:
        return None
    host = _castable_host(record, key)
    if host is None:
        return None
    charged = candidate.cost_after_adjustment.get("mana")
    if not isinstance(charged, str):
        return None
    after = mana_symbols(charged)
    if after is None or any(symbol not in MANA_SYMBOLS for symbol in host.mana_cost):
        return None
    return [
        float(after.get(symbol, 0) - host.mana_cost.get(symbol, 0)) for symbol in MANA_SYMBOLS
    ]


def _cast_key(candidate: Candidate):
    """The provenance key of the candidate's cast, None where it is a land
    play, has no ability or is not the card's first spell ability (a card's
    cast is its first spell ability, a permanent's the implicit one; the later
    ones are its activated abilities, each with a cost of its own)."""
    if candidate.land_play or not candidate.ability:
        return None
    key = candidate.ability[0]
    if key.trait_kind != TraitKind.SPELL or key.index_within_kind != 0:
        return None
    return key


def _castable_host(record: EffectRecord, key):
    """The source card whose printed cost the cast is read against; None where
    it is missing, has no cost, is another face than the key's or is on the
    battlefield."""
    host = next(
        (entity for entity in record.state.entities if entity.id == record.state.refs.source),
        None,
    )
    if host is None or host.mana_cost is None:
        return None
    if key.face != host.face or host.zone == Zone.BATTLEFIELD:
        return None
    return host


def supervises_created_objects(record: EffectRecord) -> bool:
    """Effect halves, in-place rewrites and the rewrite holding its set-aside
    ability's run (whose events no effect half holds) carry created-objects
    targets; any other rewrite ran another ability, whose effect half
    supervises it, and one whose incoming event is unknown tells no edit."""
    match record.payload:
        case ResolutionPayload():
            return True
        case RewritePayload() as payload:
            return payload.rewritten is True or payload.holds_buffered_run
    return False


def global_targets(record: EffectRecord) -> HeadRow | None:
    """The global head's targets at ``[GLOBAL]``: turns and phases added or
    skipped, and day becoming night or night day. Supervised by the records
    that supervise the created-objects head, whose events list every such
    change; None for any other."""
    if not supervises_created_objects(record):
        return None
    counts = dict.fromkeys(_TURN_STRUCTURE, 0.0)
    day_night = DayNightChange.UNCHANGED
    for event in events_of(record):
        if event.type in _TURN_STRUCTURE:
            counts[event.type] += _turn_structure_count(event)
        elif event.type is EventType.DAY_NIGHT_CHANGED:
            day_night = _day_night_of(event)
    row = GLOBAL_LAYOUT.blank()
    GLOBAL_LAYOUT.put(row, GlobalField.TURN_STRUCTURE_CHANGE, list(counts.values()))
    GLOBAL_LAYOUT.put(row, GlobalField.DAY_NIGHT_CHANGE, DAY_NIGHT_CHANGES.index(day_night))
    return row


def _day_night_of(event) -> DayNightChange:
    if event.params.get("to") == "day":
        return DayNightChange.BECAME_DAY
    return DayNightChange.BECAME_NIGHT


def _turn_structure_count(event) -> float:
    """What one turn-structure event adds or skips: its ``count`` for each
    player it names (one event names every player affected)."""
    return float(event.params.get("count", 1) or 1) * max(len(event.subjects), 1)


#: The turn-structure events, in ``turn_structure_change``'s member order.
_TURN_STRUCTURE: tuple[EventType, ...] = (
    EventType.TURN_ADDED, EventType.TURN_SKIPPED,
    EventType.PHASE_ADDED, EventType.PHASE_SKIPPED,
)


#: Every event type the record heads (verdict, global, created-objects) read:
#: what a lethality copy keeps of its source's events, as it changes none.
RECORD_HEAD_EVENTS: frozenset[EventType] = frozenset({
    *_EFFECT_OBJECTS, *_TURN_STRUCTURE, EventType.DAY_NIGHT_CHANGED,
    EventType.TOKEN_CREATED,
})


def created_objects_targets(record: EffectRecord) -> tuple[list[float], list[bool]]:
    """The created-objects head's targets at ``[GLOBAL]`` (FR-078), and which
    columns the record says.

    Tokens and effect objects, each kind in groups; scripted groups first
    by id, then the rest by descending count; the flag past the last slot
    marks more than K groups. A slot no group
    fills trains its present flag alone, and a group's controller and
    counters are trained only where its event names them.
    """
    groups: dict[tuple, CreatedGroup] = {}
    for event in events_of(record):
        found = CreatedGroup.of(event.type, event.params, record.actor_player)
        if found is None:
            continue
        group = groups.setdefault(found.key, found)
        group.count += int(event.params.get("count", 1) or 1)

    ordered = sorted(
        (g for g in groups.values() if g.scripted), key=lambda g: g.id,
    ) + sorted(
        (g for g in groups.values() if not g.scripted), key=lambda g: -g.count,
    )
    target = [0.0] * CREATED_OBJECTS_WIDTH
    known = [False] * CREATED_OBJECTS_WIDTH
    for slot in range(CREATED_OBJECT_SLOTS):
        known[slot * CREATED_SLOT_WIDTH + CreatedSlot.PRESENT] = True
    for slot, group in enumerate(ordered[:CREATED_OBJECT_SLOTS]):
        group.write(target, known, slot * CREATED_SLOT_WIDTH)
    target[-1] = 1.0 if len(ordered) > CREATED_OBJECT_SLOTS else 0.0
    known[-1] = True
    return target, known


@dataclass
class CreatedGroup:
    """Objects one record created that the head counts as one group (FR-078):
    tokens by token-script id where the event names one, else by
    characteristics; a continuous effect by what it
    does (its ``layers``); and every delayed trigger of the record as one
    effect group, since its event names nothing but the source that set it
    up (:data:`_DELAYED_TRIGGERS`)."""

    kind: CreatedKind
    scripted: bool
    id: str
    power: object = None
    toughness: object = None
    types: str = ""
    keywords: tuple = ()
    #: Whether a player other than the actor controls the group; None where
    #: the event does not say.
    other_controller: bool | None = None
    #: Counter type to count, None where the event does not say.
    counters: dict[str, int] | None = None
    #: The slot terms a token's event does not establish beside the
    #: controller and the counters (:meth:`_token`).
    unestablished: frozenset[CreatedTerm] = frozenset()
    count: int = 0

    @classmethod
    def of(cls, event_type: EventType, params: dict, actor: str) -> CreatedGroup | None:
        if event_type is EventType.TOKEN_CREATED:
            return cls._token(params, actor)
        if event_type is EventType.CONTINUOUS_EFFECT_CREATED:
            return cls(kind=CreatedKind.EFFECT, scripted=False, id=str(params.get("layers", "")))
        if event_type is EventType.DELAYED_TRIGGER_CREATED:
            return cls(kind=CreatedKind.EFFECT, scripted=False, id=_DELAYED_TRIGGERS)
        return None

    @classmethod
    def _token(cls, params: dict, actor: str) -> CreatedGroup:
        script = params.get("token_script_id") or None
        traits = params.get("characteristics") or {}
        controller = traits.get("controller")
        counters = traits.get("counters")
        types = str(traits.get("types", ""))
        return cls(
            kind=CreatedKind.TOKEN, scripted=script is not None, id=str(script or ""),
            power=traits.get("power"), toughness=traits.get("toughness"),
            types=types, keywords=_keywords_of(traits),
            other_controller=None if controller is None else controller != actor,
            counters=dict(counters) if isinstance(counters, dict) else None,
            unestablished=_token_unestablished(bool(traits), script is not None, types),
        )

    @property
    def key(self) -> tuple:
        if self.scripted:
            return ("script", self.id)
        if self.kind is not CreatedKind.TOKEN:
            return (self.kind, self.id)
        return ("traits", self.types, self.power, self.toughness,
                tuple(sorted(map(str, self.keywords))))

    @property
    def unsaid(self) -> frozenset[CreatedTerm]:
        """The slot terms this group's events do not establish, which train
        nothing: the controller and the counters where the event names none,
        and what a token's event leaves unsaid (:data:`unestablished`)."""
        return self.unestablished | frozenset(term for term, unsaid in (
            (CreatedTerm.OTHER_CONTROLLER, self.other_controller is None),
            (CreatedTerm.COUNTERS, self.counters is None),
        ) if unsaid)

    def write(self, target: list[float], known: list[bool], base: int) -> None:
        """This group's slot, from ``base`` on, and the columns it says."""
        self._write_known(known, base)
        target[base + CreatedSlot.PRESENT] = 1.0
        target[base + CreatedSlot.SCRIPTED] = 1.0 if self.scripted else 0.0
        target[base + CreatedSlot.COUNT] = float(self.count)
        target[base + CreatedSlot.POWER] = max(_number(self.power), 0.0)
        target[base + CreatedSlot.TOUGHNESS] = max(_number(self.toughness), 0.0)
        target[base + CreatedSlot.KIND + CREATED_KINDS.index(self.kind)] = 1.0
        if self.other_controller is not None:
            target[base + CreatedSlot.OTHER_CONTROLLER] = 1.0 if self.other_controller else 0.0
        self._write_counters(target, base)
        self._write_vocabularies(target, base)

    def _write_known(self, known: list[bool], base: int) -> None:
        unsaid = self.unsaid
        for term, span in CREATED_TERM_COLUMNS.items():
            if term not in unsaid:
                known[base + span.start:base + span.stop] = [True] * (span.stop - span.start)

    def _write_vocabularies(self, target: list[float], base: int) -> None:
        tokens = type_tokens(self.types)
        _mark_slots(target, base + CreatedSlot.TYPES,
                    (vocabulary_slot(card_type, CARD_TYPES) for card_type in tokens))
        _mark_slots(target, base + CreatedSlot.SUBTYPES,
                    (vocabulary_slot(subtype, SUBTYPES_CHANGED) for subtype in subtypes_of(tokens)))
        _mark_slots(target, base + CreatedSlot.KEYWORDS,
                    (keyword_index(str(keyword)) for keyword in self.keywords))
        for count, listed in _LIST_COUNTS:
            span = CREATED_TERM_COLUMNS[listed]
            target[base + count] = sum(target[base + span.start:base + span.stop])

    def _write_counters(self, target: list[float], base: int) -> None:
        other = base + CreatedSlot.COUNTERS + len(COUNTER_TYPES)
        for counter_type, amount in (self.counters or {}).items():
            name = str(counter_type)
            column = (
                base + CreatedSlot.COUNTERS + COUNTER_TYPES.index(name)
                if name in COUNTER_TYPES else other
            )
            target[column] += max(_number(amount), 0.0)


#: Each list's count column, the number of its members a group has.
_LIST_COUNTS = (
    (CreatedSlot.SUBTYPE_COUNT, CreatedTerm.SUBTYPES),
    (CreatedSlot.KEYWORD_COUNT, CreatedTerm.KEYWORDS),
)

#: What a token's characteristics say: with none (an in-place rewrite's
#: outgoing ``token_created`` names its count alone), none of these trains.
_DESCRIBED_BY_TRAITS = frozenset({
    CreatedTerm.TYPES, CreatedTerm.SUBTYPES, CreatedTerm.KEYWORDS,
    CreatedTerm.SUBTYPE_COUNT, CreatedTerm.KEYWORD_COUNT,
    CreatedTerm.POWER, CreatedTerm.TOUGHNESS,
})
_POWER_AND_TOUGHNESS = frozenset({CreatedTerm.POWER, CreatedTerm.TOUGHNESS})


def _token_unestablished(described: bool, scripted: bool, types: str) -> frozenset[CreatedTerm]:
    """The slot terms a token's event does not establish. Without
    characteristics, its types, subtypes, keywords, power and toughness, and
    whether it is scripted where it names no script either. With them, its
    power and toughness unless it is a creature or a Vehicle, the tokens whose
    text states them: Forge writes 0/0 for every token, a Clue's included."""
    if not described:
        return _DESCRIBED_BY_TRAITS if scripted else _DESCRIBED_BY_TRAITS | {CreatedTerm.SCRIPTED}
    tokens = type_tokens(types)
    if "creature" in tokens or "vehicle" in subtypes_of(tokens):
        return frozenset()
    return _POWER_AND_TOUGHNESS


def _mark_slots(target: list[float], start: int, indices) -> None:
    """Set the column ``start + index`` of each index the vocabulary knows."""
    for index in indices:
        if index is not None:
            target[start + index] = 1.0


def _keywords_of(traits: dict) -> tuple:
    keywords = traits.get("keywords") or ()
    if isinstance(keywords, str):
        keywords = (keywords,)
    return tuple(keywords)


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
