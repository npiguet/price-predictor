"""The checks that read a record's events: repeats inside one record,
zone-change origins, clause attribution, causes, unreadable mana and the event
types seen."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator

from effects.application.corpus_validation.findings import (
    EXAMPLES,
    Finding,
    RateReading,
    Share,
    Thresholds,
    ceiling_finding,
    floor_finding,
    share_of,
)
from effects.domain.canonical_digest import canonical_digest
from effects.domain.event_schema import (
    CAUSE_BEARING_TYPES,
    AttributionKind,
    Event,
    EventType,
    attribution_kind,
)
from effects.domain.records import (
    EffectRecord,
    RecordKind,
    RewritePayload,
)

#: The types a draw, a mill or a discard writes one event per unit of
#: (``count: 1``, the player as subject), so N cards are N identical events:
#: their repeats are by design and are measured apart. A life change is one
#: event with a ``delta``, and lifelink (702.15b) gains once per source, each
#: its own event.
ONE_PER_UNIT_TYPES = frozenset({
    EventType.CARD_DRAWN,
    EventType.CARD_MILLED,
    EventType.CARD_DISCARDED,
})


class _Repeats:
    """The events of one population repeating an earlier event of their record."""

    def __init__(self) -> None:
        self.share = Share()
        self.by_type: Counter[EventType] = Counter()

    def note(self, event: Event, repeat: bool) -> None:
        self.share.note(repeat)
        if repeat:
            self.by_type[event.type] += 1

    def finding(self, name: str, noun: str, ceiling: float | None) -> Finding:
        share = self.share
        return ceiling_finding(
            report=RateReading(
                name=name,
                rate=share.rate,
                measured=lambda limit: (
                    f"{share.hit}/{share.seen} {noun} repeat another in the "
                    f"same record ({share.rate:.1%}, {limit})"
                ),
                detail=(
                    f"{event_type}: {count}"
                    for event_type, count in self.by_type.most_common(EXAMPLES)
                ),
            ),
            ceiling=ceiling,
        )


class DuplicateEvents:
    """Byte-identical events inside one record: one outcome written twice,
    which the record-level check cannot see and which teaches the model that
    abilities deal their damage twice.

    The one-event-per-unit types (:data:`ONE_PER_UNIT_TYPES`) repeat on every
    healthy mill, so they are counted apart: the rest are
    judged near zero, the others watched until a run measures their share.
    """

    def __init__(self) -> None:
        self.rest = _Repeats()
        self.unit = _Repeats()

    def add(self, record: EffectRecord) -> None:
        seen: set[bytes] = set()
        # Not all_events: a rewrite's unedited two sides would read as a
        # repeat on every healthy record.
        for event in record.payload.listed_events():
            digest = canonical_digest(event.as_dict())
            population = self.unit if event.type in ONE_PER_UNIT_TYPES else self.rest
            population.note(event, digest in seen)
            seen.add(digest)

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        yield self.rest.finding(
            "no record repeats an event inside itself",
            "events of the other types", limits.max_duplicate_event_rate)
        yield self.unit.finding(
            "one-event-per-unit types repeat inside a record",
            "card_drawn, card_milled and card_discarded events",
            limits.max_unit_event_repeat_rate)


class ZoneChanges:
    """Where a card came from, and how often "the stack" is where it went.

    Without ``from_zone`` a graveyard recursion reads like a token entering.
    Watched, because a card made rather than moved has no origin. A channel
    mostly ``to_zone=stack`` is reporting casts rather than the board.
    """

    def __init__(self) -> None:
        #: zone_change events carrying a ``from_zone``.
        self.with_from = Share()
        self.to_zone: Counter[str] = Counter()

    def add(self, record: EffectRecord) -> None:
        for event in record.payload.all_events():
            if event.type is EventType.ZONE_CHANGE:
                self.with_from.note(bool(event.params.get("from_zone")))
                self.to_zone[str(event.params.get("to_zone"))] += 1

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        with_from = self.with_from
        to_stack = self.to_zone.get("stack", 0)
        stack_rate = share_of(to_stack, with_from.seen)
        yield floor_finding(
            report=RateReading(
                name="zone_change events say where the card came from",
                rate=with_from.rate,
                measured=lambda limit: (
                    f"{with_from.hit}/{with_from.seen} carry "
                    f"from_zone ({with_from.rate:.1%}, {limit}); {to_stack} say "
                    f"to_zone=stack ({stack_rate:.1%})"
                ),
                detail=(
                    f"to_zone={zone}: {count}"
                    for zone, count in self.to_zone.most_common(EXAMPLES)
                ),
            ),
            floor=limits.min_zone_change_from_zone_rate,
            seen=with_from.seen,
        )


def resolution_events(record: EffectRecord) -> tuple[Event, ...]:
    """Resolution events, rated by how many say something: a sub-ability
    index, the root, or an explicit unresolved. ``absent`` says nothing, since
    a pre-sentinel writer used it for both root and unresolved."""
    if record.kind is not RecordKind.RESOLUTION:
        return ()
    return record.payload.listed_events()


def fork_events(record: EffectRecord) -> tuple[Event, ...]:
    """The events a fork record lists or buffers, rated apart because the fork
    collectors are different code, and a fork whose events name no clause
    cannot be compared clause by clause with the record it mirrors. A trigger's
    firing ``event`` and a rewrite's ``incoming`` and ``outgoing`` name no
    clause by design, so they are not counted."""
    if not record.fork:
        return ()
    payload = record.payload
    if isinstance(payload, RewritePayload):
        return payload.buffered_events
    return payload.listed_events()


class Attribution:
    """Whether one population of events (``events_of``) names the clause that
    produced it."""

    def __init__(
        self,
        name: str,
        noun: str,
        events_of: Callable[[EffectRecord], tuple[Event, ...]],
        floor_of: Callable[[Thresholds], float | None],
    ) -> None:
        self.name = name
        self.noun = noun
        self.events_of = events_of
        self.floor_of = floor_of
        self.events = 0
        self.attribution: Counter[AttributionKind] = Counter()

    def add(self, record: EffectRecord) -> None:
        for event in self.events_of(record):
            self.events += 1
            self.attribution[attribution_kind(event.attributed_to)] += 1

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        named = self.events - self.attribution.get(AttributionKind.ABSENT, 0)
        rate = share_of(named, self.events)
        yield floor_finding(
            report=RateReading(
                name=self.name,
                rate=rate,
                measured=lambda limit: (
                    f"{named}/{self.events} {self.noun} name a clause "
                    f"({rate:.1%}, {limit})"
                ),
                detail=(
                    f"{state}: {count}"
                    for state, count in sorted(self.attribution.items())
                ),
            ),
            floor=self.floor_of(limits),
            seen=self.events,
        )


class CauseBearing:
    """Whether the events that declare a ``cause`` populate it.

    Over :data:`~effects.domain.event_schema.CAUSE_BEARING_TYPES` alone, since
    most types correctly never carry one. An empty ``cause`` also misleads the
    duplicate-event check: two attackers dealing the same damage to one player
    differ only by it.
    """

    def __init__(self) -> None:
        #: Per cause-bearing event type: how often it names a cause, of how often seen.
        self.by_type: dict[str, Share] = defaultdict(Share)

    def add(self, record: EffectRecord) -> None:
        for event in record.payload.all_events():
            if event.type in CAUSE_BEARING_TYPES:
                self.by_type[event.type.value].note(bool(event.params.get("cause")))

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        caused = Share.total(self.by_type.values())
        yield floor_finding(
            report=RateReading(
                name="events that declare a cause name one",
                rate=caused.rate,
                measured=lambda limit: (
                    f"{caused.hit}/{caused.seen} events of the "
                    f"{len(CAUSE_BEARING_TYPES)} cause-bearing types carry a cause "
                    f"({caused.rate:.1%}, {limit})"
                ),
                detail=(
                    f"{event_type}: {counts.hit}/{counts.seen}"
                    for event_type, counts in sorted(self.by_type.items())
                ),
            ),
            floor=limits.min_cause_rate,
            seen=caused.seen,
        )


class EmptyMana:
    """``mana_produced`` events whose ``mana_by_color`` names no mana (story 2,
    acceptance 12).

    Such an event says mana was made without saying which, and the observed-mana
    reading counts it for nothing. Watched: a healthy share is not known yet.
    Empty means no symbol with a positive amount: absent, ``{}`` or all zeros.
    """

    def __init__(self) -> None:
        self.empty = Share()
        #: Per record kind: how many of its mana_produced events were empty.
        self.by_kind: Counter[str] = Counter()

    def add(self, record: EffectRecord) -> None:
        for event in record.payload.all_events():
            if event.type is EventType.MANA_PRODUCED:
                mana = event.params.get("mana_by_color") or {}
                empty = not any(amount > 0 for amount in mana.values())
                self.empty.note(empty)
                self.by_kind[record.kind.value] += empty

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        empty = self.empty
        yield Finding.watch(
            name="mana_produced events name the mana they made",
            measured=(
                f"{empty.hit}/{empty.seen} mana_produced events have an empty "
                f"mana_by_color ({empty.rate:.1%})"
            ),
            detail=tuple(f"{kind}: {count}"
                         for kind, count in sorted(self.by_kind.items()) if count),
        )


class EventTypes:
    """Which of the declared event types the window contains.

    Watched: a short window legitimately misses rare types. It measures fires,
    where ``test_event_schema_completeness.py`` only finds types the Java
    source never references, so a type referenced from code that never runs
    shows up here alone.
    """

    def __init__(self) -> None:
        #: Every distinct event type the window named, anywhere in a record.
        self.seen: set[str] = set()

    def add(self, record: EffectRecord) -> None:
        self.seen.update(event.type.value for event in record.payload.all_events())

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        declared = {member.value for member in EventType}
        unseen = tuple(sorted(declared - self.seen))
        yield Finding.watch(
            name="declared event types are observed in the window",
            measured=(
                f"{len(self.seen)}/{len(declared)} declared event types "
                "appeared at least once"
            ),
            detail=unseen,
        )
