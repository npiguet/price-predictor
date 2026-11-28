"""The checks that read one payload type: activation outcomes and costs,
trigger fired ratios, and the rewrite channel."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, fields

from effects.application.corpus_validation.findings import (
    EXAMPLES,
    Finding,
    RateReading,
    Share,
    Thresholds,
    ceiling_finding,
    floor_finding,
    histogram,
    keep_example,
    share_of,
)
from effects.domain.event_schema import EventType
from effects.domain.records import (
    REWRITE_RESULTS_RUNNING_AN_ABILITY,
    REWRITE_RESULTS_WITHOUT_ABILITY,
    ActivationPayload,
    Costs,
    EffectRecord,
    ResolutionPayload,
    RewritePayload,
    RewriteResult,
    TriggerPayload,
    is_game_end,
)

#: The cost channels, in the order the schema lists them.
_COST_FIELDS = tuple(spec.name for spec in fields(Costs))


#: The channels a big enough window must have exercised: every deck pays mana
#: and taps many times a game, while sacrifice, discard, exile and life costs
#: are genuinely rare in a sealed pool.
_COST_FIELDS_ALWAYS_PAID = ("mana_by_color", "tapped")


#: How the rewrite histogram prints a rewrite written before the hook passed a
#: ``result``.
_NO_RESULT_LABEL = "absent"


class Activations:
    """The resolution records, read once: whether the stack items' outcomes
    vary, as a real game's do, and which cost channels the activation records
    ever populate.

    The outcome is an effect half's (FR-042b). A half with no outcome (a mana
    record, the rescue record) is not in the distinct values, but it is in the
    share of effect halves that carry none, and a half with a ``link_id``
    (a cast item, which always resolves a stack item) must have one.
    """

    def __init__(self) -> None:
        self.activations = 0
        self.halves = 0
        self.linked_halves = 0
        self.linked_without_outcome = 0
        self.with_outcome = 0
        self.outcomes: Counter[str] = Counter()
        self.cost_fields: Counter[str] = Counter()
        self.populated = 0

    def add(self, record: EffectRecord) -> None:
        if isinstance(record.payload, ResolutionPayload):
            self._add_half(record, record.payload)
        if not isinstance(record.payload, ActivationPayload):
            return
        self.activations += 1
        paid = {
            name: bool(getattr(record.payload.costs, name)) for name in _COST_FIELDS
        }
        for name, filled in paid.items():
            self.cost_fields[name] += filled
        self.populated += any(paid.values())

    def _add_half(self, record: EffectRecord, payload: ResolutionPayload) -> None:
        self.halves += 1
        linked = record.link_id is not None
        self.linked_halves += linked
        self.linked_without_outcome += linked and payload.outcome is None
        if payload.outcome:
            self.with_outcome += 1
            self.outcomes[payload.outcome.value] += 1

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        yield self._outcome_finding(limits)
        yield self._cost_finding(limits)

    def _outcome_finding(self, limits: Thresholds) -> Finding:
        shown = histogram(sorted(self.outcomes.items()))
        null_share = share_of(self.halves - self.with_outcome, self.halves)
        # A window with no effect halves holds, as an absent kind does; one
        # with enough linked halves, any of which carries no outcome, is a
        # writer path that nulls it, which varied values elsewhere would hide.
        nulled = (
            self.linked_without_outcome > 0
            and self.linked_halves >= limits.min_outcome_evidence
        )
        return Finding(
            name="outcome takes more than one value",
            ok=not nulled and (len(self.outcomes) > 1 or self.with_outcome == 0),
            measured=(
                f"{len(self.outcomes)} distinct over {self.with_outcome} "
                f"records carrying an outcome: {shown}; {null_share:.1%} of the "
                f"{self.halves} effect halves carry no outcome"
            ),
            detail=self._outcome_detail(nulled),
        )

    def _outcome_detail(self, nulled: bool) -> tuple[str, ...]:
        if nulled:
            return (
                f"{self.linked_without_outcome} of {self.linked_halves} effect halves "
                "carry a link_id and no outcome, and a cast item always resolves a "
                "stack item, so the collector writes it null on some path",
            )
        if len(self.outcomes) == 1:
            return (
                "a real game counters or fizzles something, so one value means "
                "the collector is writing a literal",
            )
        return ()

    def _cost_finding(self, limits: Thresholds) -> Finding:
        shown = ", ".join(
            f"{name} {self.cost_fields[name]}" for name in _COST_FIELDS
        )
        dead = [
            name for name in _COST_FIELDS_ALWAYS_PAID
            if not self.cost_fields[name]
        ]
        enough = self.activations >= limits.min_cost_evidence
        broken = self._costs_broken(dead, enough)
        detail = self._cost_detail(limits, dead, enough, broken)
        return Finding(
            name="cost fields are not all empty",
            ok=not broken,
            measured=(
                f"{self.populated}/{self.activations} activation records "
                f"paid something ({shown})"
            ),
            detail=detail,
        )

    def _costs_broken(self, dead: list[str], enough: bool) -> bool:
        """Nothing paid anywhere is a defect at any size; one dead channel only
        once the window is big enough to blame the collector, not the pool."""
        return bool(self.activations and (
            not self.populated or (enough and dead)
        ))

    def _cost_detail(
        self, limits: Thresholds, dead: list[str], enough: bool, broken: bool,
    ) -> tuple[str, ...]:
        if broken:
            return (
                f"never populated over {self.activations} activation records: "
                + ", ".join(dead or _COST_FIELDS),
                "reading a Cost object whose parts were never the ones paid "
                "looks exactly like this",
            )
        if dead and not enough:
            return (
                f"{', '.join(dead)} unexercised, but {self.activations} "
                f"activation records is under the {limits.min_cost_evidence} "
                "this would need to mean anything",
            )
        return ()


_GAME_END = frozenset({EventType.PLAYER_WON, EventType.PLAYER_LOST})


class Triggers:
    """Fired against not-fired, aggregate and per evaluated mode, because a
    mode drawing no negatives hides behind every other mode's balance."""

    #: Trigger records of games that ended in the window needed before the
    #: floor judges: fewer say too little about one run.
    MIN_FINISHED = 50

    def __init__(self) -> None:
        #: Per evaluated mode: how often it fired, of how often it was asked.
        self.modes: dict[str, Share] = defaultdict(Share)
        #: Per game: how often its trigger records fired, of how many.
        self.games: dict[str, Share] = defaultdict(Share)
        #: Games that ended in the window, by their game-end markers.
        self.ended: set[str] = set()

    def add(self, record: EffectRecord) -> None:
        payload = record.payload
        if is_game_end(record):
            self.ended.add(record.game_id)
        if not isinstance(payload, TriggerPayload):
            return
        self.games[record.game_id].note(payload.fired)
        # Forge's own mode name where written: the event-type vocabulary is
        # far coarser than Forge's trigger modes.
        mode = payload.event.params.get("mode") or payload.event.type.value
        self.modes[str(mode)].note(payload.fired)

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        fired = Share.total(self.modes.values())
        skewed = sorted(
            ((counts.rate, mode, counts) for mode, counts in self.modes.items()),
            reverse=True,
        )
        yield ceiling_finding(
            report=RateReading(
                name="trigger records draw negatives against positives",
                rate=fired.rate,
                measured=lambda limit: (
                    f"{fired.hit}:{fired.seen - fired.hit} fired:not-fired over "
                    f"{fired.seen} trigger records ({fired.rate:.1%} fired, {limit})"
                ),
                detail=(
                    f"{mode}: {counts.hit}:{counts.seen - counts.hit} "
                    f"({rate:.1%} fired)"
                    for rate, mode, counts in skewed[:EXAMPLES]
                ),
            ),
            ceiling=limits.max_trigger_fired_share,
        )
        yield self._positives(limits)

    def _positives(self, limits: Thresholds) -> Finding:
        """The floor over the games that ended in the window. A fired trigger
        record is written when its game ends (the per-line reservoir), an
        unfired one as drawn, so a game still running holds its negatives
        alone. A game has ended when its game-end marker is read, which the
        collector writes after every fired trigger record of the game."""
        finished = Share.total(share for game, share in self.games.items()
                               if game in self.ended)
        name = "trigger records hold positives"
        if finished.seen < self.MIN_FINISHED:
            return Finding.watch(name, (
                f"{finished.seen} trigger records of games that ended in the window, under "
                f"the {self.MIN_FINISHED} the floor judges at ({finished.hit} fired)"))
        return floor_finding(
            report=RateReading(
                name=name,
                rate=finished.rate,
                measured=lambda limit: (
                    f"{finished.hit}:{finished.seen - finished.hit} fired:not-fired over "
                    f"{finished.seen} trigger records of {len(self.ended & set(self.games))} "
                    f"games that ended ({finished.rate:.1%} fired, {limit})"
                ),
                detail=(),
            ),
            floor=limits.min_trigger_fired_share,
            seen=finished.seen,
        )


@dataclass(slots=True)
class _ResultCounts:
    """One replacement result's rewrite records, and what they carry."""

    with_outgoing: int = 0
    with_replaced_by: int = 0
    #: Damage replacements naming the ability they set aside (``buffered``).
    with_buffered: int = 0
    #: Records naming an ability either way, ``replaced_by`` or ``buffered``,
    #: each counted once: a ``ReplaceDamage`` runs in place and sets its
    #: sub-ability aside, so one record can carry both (Forcefield).
    naming: int = 0
    seen: int = 0


class Rewrites:
    """The rewrite channel's four findings, all read off one result histogram."""

    def __init__(self) -> None:
        self.rewrites = 0
        #: Keyed by result; None for a rewrite written before the hook passed one.
        self.results: dict[RewriteResult | None, _ResultCounts] = defaultdict(_ResultCounts)
        #: Result-carrying rewrites whose ``outgoing`` equals ``incoming``.
        self.identity = 0
        self.identity_examples: list[str] = []
        #: ``prevented``/``skipped`` records carrying an ``outgoing`` or a
        #: ``replaced_by``, buffered records naming another line as run
        #: instead or holding events of a run that never came, and records
        #: whose unknown incoming event has an outgoing one.
        self.impossible = 0
        self.impossible_examples: list[str] = []

    def add(self, record: EffectRecord) -> None:
        payload = record.payload
        if not isinstance(payload, RewritePayload):
            return
        self.rewrites += 1
        counts = self.results[payload.result]
        counts.with_outgoing += payload.outgoing is not None
        counts.with_replaced_by += bool(payload.replaced_by)
        counts.with_buffered += payload.buffered is not None
        counts.naming += bool(payload.replaced_by) or payload.buffered is not None
        counts.seen += 1
        if payload.result is None:
            # Pre-contract shard: its writer always produced an identity
            # ``outgoing``.
            return
        example = f"{record.record_id} ({payload.result.value})"
        if payload.outgoing is not None and (
            payload.outgoing.as_dict() == payload.incoming.as_dict()
        ):
            self.identity += 1
            keep_example(self.identity_examples, example)
        if _disagrees(payload):
            self.impossible += 1
            keep_example(self.impossible_examples, example)

    def findings(self, limits: Thresholds) -> Iterator[Finding]:
        yield self._say_what_happened()
        yield self._do_not_copy_their_event()
        yield self._outcomes_agree_with_their_payload()
        yield self._name_the_substituted_ability(limits)

    def _without_a_result(self) -> int:
        """Rewrites written before the hook passed a result. Read through
        ``.get`` so a healthy window grows no ``absent`` row."""
        counts = self.results.get(None)
        return counts.seen if counts else 0

    def _by_name(self) -> list[tuple[str, _ResultCounts]]:
        """Each result's counts under its wire spelling, in spelling order."""
        return sorted(
            (
                (_NO_RESULT_LABEL if result is None else result.value, counts)
                for result, counts in self.results.items()
            ),
            key=lambda row: row[0],
        )

    def _shown(self) -> str:
        """The result histogram, for whichever rewrite finding is printing."""
        return histogram((name, counts.seen) for name, counts in self._by_name())

    def _say_what_happened(self) -> Finding:
        """Which of the five replacement outcomes the handler reported.

        Judged at zero: a missing result is a pre-contract shard in the window
        or a hook reading the wrong argument, and both are worth stopping for.
        """
        absent = self._without_a_result()
        named = self.rewrites - absent
        return Finding(
            name="rewrite records say which replacement result happened",
            ok=absent == 0,
            measured=(
                f"{named}/{self.rewrites} rewrite records carry a result "
                f"({self._shown()})"
            ),
            detail=() if absent == 0 else (
                f"{absent} carry none: either the window reaches back to shards "
                "collected before the hook passed one, or the listener is "
                "reading the wrong argument slot",
            ),
        )

    def _do_not_copy_their_event(self) -> Finding:
        """``outgoing`` copying ``incoming`` says nothing; null says "not
        rewritten in place". Counted only over records carrying a ``result``,
        since a pre-contract writer had no null to write."""
        judged = self.rewrites - self._without_a_result()
        rate = share_of(self.identity, judged)
        return Finding(
            name="a rewrite's outgoing event is not a copy of its incoming one",
            ok=self.identity == 0,
            measured=(
                f"{self.identity}/{judged} result-carrying rewrites "
                f"repeat their incoming event as outgoing ({rate:.1%})"
            ),
            detail=tuple(self.identity_examples),
        )

    def _outcomes_agree_with_their_payload(self) -> Finding:
        """``prevented`` and ``skipped`` cannot carry a payload, and a
        buffered damage replacement keeps its shape (:func:`_disagrees`).

        Both return before ``executeReplacementUnobserved`` runs any ability, so
        an ``outgoing`` or ``replaced_by`` on one is a listener reading a stale
        argument; a ``Prevent$ True`` rider is set aside (``buffered``), never
        run instead. A buffered ability is also in ``replaced_by`` only as the
        line whose own ability ran in place (Forcefield). ``not_replaced`` is
        not judged: its prevention branch writes ``PreventedAmount`` before
        returning.
        """
        ran = ", ".join(
            f"{name} {counts.with_outgoing}/{counts.seen} with outgoing, "
            f"{counts.with_replaced_by}/{counts.seen} with replaced_by"
            for name, counts in self._by_name()
        ) or "none"
        cannot = sorted(r.value for r in REWRITE_RESULTS_WITHOUT_ABILITY)
        return Finding(
            name="outgoing is null on the results that rewrote nothing",
            ok=self.impossible == 0,
            measured=(
                f"{self.impossible} records contradict their payload ({'/'.join(cannot)} "
                f"with an outgoing or a replaced_by, a buffered ability of another "
                f"line than the one run instead or with events of a run that never "
                f"came, an outgoing beside an unknown incoming event), "
                f"of {self.rewrites} rewrites ({ran})"
            ),
            detail=tuple(self.impossible_examples),
        )

    def _name_the_substituted_ability(self, limits: Thresholds) -> Finding:
        """Which ability ran instead, on the outcomes that ran one; a resolver
        that keys nothing reads zero here."""
        seen = named = 0
        for result in REWRITE_RESULTS_RUNNING_AN_ABILITY:
            counts = self.results.get(result)
            if counts:
                # A buffered damage replacement names its ability in
                # ``buffered``, its ``replaced_by`` empty by design.
                named += counts.naming
                seen += counts.seen
        rate = share_of(named, seen)
        return floor_finding(
            report=RateReading(
                name="rewrites name the ability that ran instead",
                rate=rate,
                measured=lambda limit: (
                    f"{named}/{seen} replaced/updated records name a replaced_by "
                    f"key ({rate:.1%}, {limit})"
                ),
                detail=(
                    f"{name}: {counts.with_replaced_by}/{counts.seen} name one, "
                    f"{counts.with_buffered} a buffered one"
                    for name, counts in self._by_name()
                ),
            ),
            floor=limits.min_rewrite_replaced_by_rate,
            seen=seen,
        )


def _disagrees(payload: RewritePayload) -> bool:
    """A rewrite whose payload contradicts itself: a ``prevented`` or
    ``skipped`` result with an ``outgoing`` or a ``replaced_by``; an ability
    set aside (``buffered``) beside an ability run instead of another line,
    or events of a run that never came (``buffered_ran`` false); an
    ``outgoing`` beside an unknown incoming event, which can be compared with
    nothing.

    A damage replacement names an ability both ways only when its own
    ``ReplaceDamage``, ``ReplaceSplitDamage`` or ``ReplaceEffect`` ability ran
    in the event's place and Forge set that ability's sub-ability aside
    (Forcefield): one resolver keys a sub-ability to its root's line, so
    ``replaced_by`` and ``buffered`` then hold the same keys."""
    return (
        _result_carries_a_payload(payload)
        or _buffered_contradicts(payload)
        or _outgoing_beside_unknown_incoming(payload)
    )


def _result_carries_a_payload(payload: RewritePayload) -> bool:
    """A ``prevented`` or ``skipped`` result with an ``outgoing`` or a
    ``replaced_by``."""
    if payload.result not in REWRITE_RESULTS_WITHOUT_ABILITY:
        return False
    return payload.outgoing is not None or bool(payload.replaced_by)


def _buffered_contradicts(payload: RewritePayload) -> bool:
    """An ability set aside beside another line run instead, or beside events
    of a run that never came."""
    if payload.buffered is None:
        return False
    return _runs_another_line(payload) or _buffered_events_never_ran(payload)


def _runs_another_line(payload: RewritePayload) -> bool:
    return bool(payload.replaced_by) and payload.replaced_by != payload.buffered


def _buffered_events_never_ran(payload: RewritePayload) -> bool:
    return not payload.buffered_ran and bool(payload.buffered_events)


def _outgoing_beside_unknown_incoming(payload: RewritePayload) -> bool:
    return payload.incoming_unknown and payload.outgoing is not None
