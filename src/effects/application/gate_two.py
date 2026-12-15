"""Gate 2: does the prediction move the rules' way when a keyword is removed?

The perturbation is model-side and paired: each record is built twice in one
batch, as collected and with the keyword stripped from its carrier, so the two
predictions differ in the keyword alone. The pairs run through the one chunked
forward (:mod:`effects.application.record_forward`), at the precision every
other scorer reads. The count and the agreement describe
one population, decided by the table's own predicate
(:mod:`effects.domain.damage_step_keywords`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import batched, chain, islice
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from effects.application.gate_two_moves import MoveTally, PredictedMove
from effects.application.probe_diff import ProbeJoin
from effects.application.record_forward import BATCH_RECORDS
from effects.domain.damage_step_keywords import (
    DAMAGE_STEP_KEYWORDS,
    MIN_DIRECTION_AGREEMENT,
    MIN_QUALIFYING_RECORDS,
    CombatParticipant,
    DamageStepKeyword,
    KeywordEffect,
    KeywordResolver,
    qualifying_observations,
)
from effects.domain.evaluation_report import (
    CheckName,
    CheckResult,
    CheckStatus,
    KeywordVerdict,
)
from effects.domain.head_decoding import HeadReading
from effects.domain.output_layout import FIELDS_BY_NAME, READINGS, FieldType, output_fields
from effects.domain.records import EffectRecord, distinct_records
from effects.domain.strata import Stratum
from effects.domain.surface_builder import NO_STRIP

if TYPE_CHECKING:
    from effects.application.evaluation_context import EvaluationContext
    from effects.application.model_loading import Runnable
    from effects.application.record_forward import RecordChunk, RecordForward
    from effects.application.surface_batching import SurfaceBatcher

logger = logging.getLogger(__name__)

#: Records read eagerly before gate 2 loads its checkpoint: the loader measures
#: each slot kind's width from real records.
SLOT_WIDTH_SAMPLE = 8

PROGRESS_EVERY_RECORDS = 50_000

#: Observations per forward pass: each is built twice, as collected and
#: perturbed, in one batch.
BATCH_OBSERVATIONS = BATCH_RECORDS // 2


class Observation(NamedTuple):
    """One qualifying perturbation: a combat, the keyword row it qualifies
    for, and the carrier whose keyword the twin build strips."""

    record: EffectRecord
    row: DamageStepKeyword
    participant: CombatParticipant


class FieldAgreement(NamedTuple):
    """How many of one effect's scored observations moved the rules' way."""

    agreeing: int
    scored: int


@dataclass(slots=True)
class KeywordScore:
    """One keyword's population and how much of it agreed, tallied while the
    pass reads.

    ``qualifying`` counts distinct records (FR-119's 200 is a count of
    combats); ``observations`` counts (record, carrier) perturbations, since
    each carrier is its own; ``agreeing`` the observations that moved every
    field the rules' way.
    """

    qualifying: int = 0
    agreeing: int = 0
    #: ``effect label -> (agreeing, scored)``.
    per_field: dict[str, FieldAgreement] = field(default_factory=dict)
    observations: int = 0
    #: Perturbations left unqualified: the carrier's keyword shares an ability
    #: slot with other keywords, so no strip removes its statement.
    unqualified: int = 0
    #: Each scored effect's predicted move beside its right move: reported,
    #: never routed.
    moves: MoveTally = field(default_factory=MoveTally)
    #: The record ids ``qualifying`` has counted, so a record observed once
    #: per carrier counts once.
    counted: set[str] = field(default_factory=set, init=False, repr=False, compare=False)

    def refuse(self) -> None:
        """Count one perturbation the strip could not make."""
        self.unqualified += 1

    def add(self, record_id: str, agreed: bool, per_effect: dict[str, bool]) -> None:
        """Fold in one observation of record ``record_id``."""
        if record_id not in self.counted:
            self.counted.add(record_id)
            self.qualifying += 1
        self.observations += 1
        self.agreeing += 1 if agreed else 0
        for label, ok in per_effect.items():
            agreeing, scored = self.per_field.get(label, FieldAgreement(0, 0))
            self.per_field[label] = FieldAgreement(
                agreeing + (1 if ok else 0), scored + 1,
            )


def read_field(vector: torch.Tensor, output: str, category: str | None) -> float:
    """One output's prediction as a single scalar, scaled by ``P(affected)``:
    a per-entity field, or a class's reading off its ladder
    (``output_layout.READINGS``).

    Scaled because the field heads train only where an entity was affected, so
    a move to "unaffected" (removing first strike leaves the blocker untouched
    in the first-strike step) shows in the affected output alone. Any other field type
    raises: a row naming one is a table bug.
    """
    reading = HeadReading(vector)
    if output in READINGS:
        return float(reading.ladder_amount(*READINGS[output]))
    spec = FIELDS_BY_NAME[output]
    if spec.type.has_magnitude:
        return float(reading.expected(spec.name))
    if spec.type is FieldType.CATEGORICAL:
        if category is None:
            raise ValueError(f"gate 2 reads a class of {spec.name}, and names none")
        return float(reading.p_class(spec.name, category))
    raise ValueError(
        f"gate 2 cannot read {spec.name}: no rule for a {spec.type} field"
    )


@dataclass(frozen=True, slots=True)
class PairedVectors:
    """One perturbation's output vectors: ``present`` and ``stripped`` map a
    subject id to its vector in the build as collected and in the twin with the
    keyword removed."""

    present: dict[str, torch.Tensor]
    stripped: dict[str, torch.Tensor]


def score_observation(
    row: DamageStepKeyword,
    participant: CombatParticipant,
    vectors: PairedVectors,
    *,
    active: frozenset[str],
) -> tuple[bool, dict[str, bool]]:
    """Whether one perturbation moved every field it should have.

    ``vectors`` holds each subject's output vector in the two builds. An
    effect agrees when present minus stripped has the row's sign, so a
    prediction that did not move disagrees; an effect read at several subjects
    (infect's counters on each creature its damage was dealt to) agrees when it
    moves the rules' way at every one. An effect this combat cannot show
    (infect's creature and player fields are exclusive) or a field outside
    ``active`` is left unscored rather than counted against the keyword.
    """
    return agreement(observation_moves(row, participant, vectors, active=active))


def observation_moves(
    row: DamageStepKeyword,
    participant: CombatParticipant,
    vectors: PairedVectors,
    *,
    active: frozenset[str],
) -> tuple[PredictedMove, ...]:
    """Every predicted move one perturbation makes, keyword present minus
    stripped, at each subject of each effect :func:`score_observation`
    scores, in the row's order: the agreement reads their signs, the move
    report their sizes."""
    return tuple(
        move for effect in row.effects
        if all(name in active for name in output_fields(effect.field))
        and effect.observable(participant)
        for move in _effect_moves(effect, participant, vectors)
    )


def agreement(moves: Iterable[PredictedMove]) -> tuple[bool, dict[str, bool]]:
    """Whether every move has its effect's sign, and per effect whether all
    its subjects' moves do; nothing agrees when there is no move."""
    per_effect: dict[str, bool] = {}
    for move in moves:
        label = move.effect.label
        per_effect[label] = per_effect.get(label, True) and _agrees(move.effect, move.predicted)
    return bool(per_effect) and all(per_effect.values()), per_effect


def _effect_moves(
    effect: KeywordEffect, participant: CombatParticipant, vectors: PairedVectors,
) -> list[PredictedMove]:
    """The effect's move at each of its subjects both builds hold."""
    return [
        PredictedMove(effect, subject,
                      _change(effect, vectors.present[subject], vectors.stripped[subject]))
        for subject in participant.subjects(effect.subject)
        if subject in vectors.present and subject in vectors.stripped
    ]


def _change(effect: KeywordEffect, before: torch.Tensor, after: torch.Tensor) -> float:
    """One subject's predicted move on the effect's field, keyword present
    minus stripped."""
    return (read_field(before, effect.field, effect.category)
            - read_field(after, effect.field, effect.category))


def _agrees(effect: KeywordEffect, change: float) -> bool:
    """Whether a move has the effect's sign; no move agrees with neither."""
    return change > 0 if effect.direction > 0 else change < 0


def score_keywords(
    records, rows: tuple[DamageStepKeyword, ...], runnable: Runnable,
    probes: ProbeJoin | None = None,
) -> dict[str, KeywordScore]:
    """Run every qualifying perturbation and tally the eight rows.

    ``records`` is consumed as a stream; only a chunk's worth is ever held.
    Every read is taken inside the forward's ``running()``, so the modules
    stay in evaluation mode, with no gradient and the scorers' autocast,
    until the last one. ``probes``, when given, is handed every probe fork
    and every scored observation, for the probe diff.
    """
    resolver = runnable.keyword_resolver()
    tally = _Tally(
        {row.keyword: KeywordScore() for row in rows},
        active=frozenset(spec.name for spec in runnable.fields),
        probes=probes if probes is not None else ProbeJoin(),
    )
    progress = _Progress()
    forward = runnable.forward()
    observations = _qualifying(
        _handing_forks(distinct_records(records), tally.probes), rows, resolver, progress)
    with forward.running():
        for chunk in batched(observations, BATCH_OBSERVATIONS):
            chunk = list(chunk)
            tally.fold(chunk, _paired(chunk, forward, runnable.batcher))
    progress.log()
    return tally.scores


@dataclass(slots=True)
class _Progress:
    """Records read and observations found, for the periodic progress line."""

    read: int = 0
    observed: int = 0
    started: float = field(default_factory=time.monotonic)

    def log(self) -> None:
        logger.info(
            "gate 2: %d records read, %d observations scored (%.0fs)",
            self.read, self.observed, time.monotonic() - self.started,
        )


def _handing_forks(
    records: Iterable[EffectRecord], probes: ProbeJoin,
) -> Iterator[EffectRecord]:
    """``records`` unchanged, each probe fork also handed to ``probes`` as it
    passes."""
    for record in records:
        if record.is_probe:
            probes.fork(record)
        yield record


def _qualifying(
    records, rows: tuple[DamageStepKeyword, ...], resolver: KeywordResolver,
    progress: _Progress,
) -> Iterator[Observation]:
    """Every qualifying observation, read lazily from distinct ``records``.

    A fork never qualifies: it re-runs a real board the population already
    holds, so it would count that combat twice toward the threshold. Nor does
    a record's repeated row, which the caller drops: a curated stratum repeats
    one for every added copy, and each record is observed once (FR-068a).
    """
    for record in records:
        progress.read += 1
        if progress.read % PROGRESS_EVERY_RECORDS == 0:
            progress.log()
        if record.fork or record.interventional:
            continue
        for row, participant in qualifying_observations(record, rows, resolver):
            progress.observed += 1
            yield Observation(record, row, participant)


def _paired(
    chunk: list[Observation], forward: RecordForward, batcher: SurfaceBatcher,
) -> RecordChunk:
    """One chunk of observations through the forward, paired in one batch:
    every record as collected, then each twin in the same order.

    The twin strips the row's keyword from its carrier in both places the
    input states it (root spec § 9.6, research M5): the kept flag is cleared
    and every line of the keyword is dropped, printed or granted, so the
    carrier is left with no line of it (``SurfaceBuilder.build``). The damage
    assignment is no input, so nothing else in the twin states what the
    keyword does.
    """
    built = [observation.record for observation in chunk] * 2
    strips = [NO_STRIP] * len(chunk) + [
        {observation.participant.carrier.id: frozenset({observation.row.keyword})}
        for observation in chunk
    ]
    (paired,) = forward.records(built, batcher, size=len(built), strips=strips)
    return paired


@dataclass(frozen=True, slots=True)
class _Tally:
    """The eight rows' scores, and what reading one observation needs."""

    scores: dict[str, KeywordScore]
    active: frozenset[str]
    probes: ProbeJoin = field(default_factory=ProbeJoin)

    def fold(self, chunk: list[Observation], paired: RecordChunk) -> None:
        """Score one paired chunk and fold it into :attr:`scores`.

        A carrier whose keyword shares an ability slot with others keeps the
        slot's statement, so the twin differs by more than the keyword's
        absence: that observation is counted unqualified, not scored.
        """
        outputs, surfaces = paired.at_entities(), paired.surfaces
        for offset, (record, row, participant) in enumerate(chunk):
            twin = len(chunk) + offset
            if participant.carrier.id in surfaces[twin].unremovable:
                self.scores[row.keyword].refuse()
                continue
            moves = observation_moves(
                row, participant,
                PairedVectors(
                    _subject_vectors(surfaces[offset], outputs[offset], row, participant),
                    _subject_vectors(surfaces[twin], outputs[twin], row, participant),
                ),
                active=self.active,
            )
            score = self.scores[row.keyword]
            score.add(record.record_id, *agreement(moves))
            score.moves.fold(record, participant, moves)
            self.probes.observe(record, row, participant, moves)


def _subject_vectors(
    surface, outputs: torch.Tensor, row: DamageStepKeyword,
    participant: CombatParticipant,
) -> dict[str, torch.Tensor]:
    """The per-entity head's output row for each subject this row reads; ``outputs`` is
    the surface's, one row per entity slot.

    Per surface, because dropping the keyword's ability token shifts every
    slot after it.
    """
    wanted = {
        subject for effect in row.effects for subject in participant.subjects(effect.subject)
    }
    found: dict[str, torch.Tensor] = {}
    for column, index in enumerate(surface.entity_slots):
        key = surface.slots[index].subject_id
        if key in wanted:
            found[key] = outputs[column]
    return found


def evaluate_keyword(row: DamageStepKeyword, score: KeywordScore) -> KeywordVerdict:
    """Route one keyword: pass, or send it to a stage-three probe (FR-119).

    Under-sampled routes the same way as wrong: treating untested as passed is
    how a canary stops being one. The per-field agreement is reported but never
    routes; it says *which* field did not move, e.g. a magnitude learned
    without its consequence. Nor do the moves: how much of the right move each
    effect made is a report line beside the verdict (decision D11).
    """
    qualifying, observations = score.qualifying, score.observations
    agreement = score.agreeing / observations if observations else 0.0
    if qualifying < MIN_QUALIFYING_RECORDS:
        routed, reason = True, (
            f"under-sampled: {qualifying} qualifying records < "
            f"{MIN_QUALIFYING_RECORDS}"
        )
    elif agreement < MIN_DIRECTION_AGREEMENT:
        routed, reason = True, (
            f"direction agreement {agreement:.1%} < "
            f"{MIN_DIRECTION_AGREEMENT:.0%} on {', '.join(row.fields)}"
            f" over {observations} observations"
        )
    else:
        routed, reason = False, (
            f"direction agreement {agreement:.1%} over {observations} observations"
        )
    return KeywordVerdict(
        row.keyword, qualifying, agreement, routed_to_probe=routed,
        reason=reason + _render_per_field(score.per_field) + _render_unqualified(score),
        observations=observations, unqualified=score.unqualified,
        moves=score.moves.summary(row),
    )


def _render_unqualified(score: KeywordScore) -> str:
    """The tail naming the carriers the strip could not qualify, or nothing."""
    if not score.unqualified:
        return ""
    return (f"; {score.unqualified} carriers unqualified: the keyword's statement "
            f"is shared with other keywords")


def _render_per_field(per_field: dict[str, FieldAgreement]) -> str:
    """The per-effect tail of a keyword's report line, or nothing."""
    if not per_field:
        return ""
    parts = [
        f"{label} {agreeing / scored:.0%}"
        for label, (agreeing, scored) in per_field.items() if scored
    ]
    return f" ({', '.join(parts)})" if parts else ""


def evaluate_gate_two(verdicts: list[KeywordVerdict]) -> CheckResult:
    """The canary's routing report; it blocks nothing (FR-119)."""
    routed = [v.keyword for v in verdicts if v.routed_to_probe]
    detail = (
        "all eight keywords pass; no stage-three probe machinery is needed"
        if not routed
        else f"routed to a stage-three probe: {', '.join(routed)}"
    )
    return CheckResult(
        CheckName.GATE_2, CheckStatus.REPORTED, detail,
        {v.keyword: v.direction_agreement for v in verdicts},
    )


def gate_two_records(provenance, *, shards: Sequence[Path]) -> Iterator:
    """The combat records of the checkpoint's **game-disjoint** games (FR-120).

    Game-disjoint rather than card-disjoint: the gate asks whether the model
    uses a keyword it has seen, and holding out the carriers would empty most
    populations to answer gate 1's question. Read from the curated corpus,
    never the raw shards, which also hold records curation refused.
    ``shards`` are the corpus's listed game-disjoint shards.
    """
    from effects.domain.records import RecordKind
    from effects.infrastructure.shard_io import read_shards_matching

    games = frozenset(provenance.game_disjoint_games)
    if not games:
        return iter(())
    return read_shards_matching(shards, game_ids=games, kinds={RecordKind.COMBAT})


class GateTwoOutcome(NamedTuple):
    """Gate 2's report line, the per-keyword verdicts it summarizes, and the
    probe diff's lines, read in the same pass."""

    check: CheckResult
    verdicts: list[KeywordVerdict]
    probe_diff: list[CheckResult]


def run_gate_two(
    context: EvaluationContext,
    rows: tuple[DamageStepKeyword, ...] = DAMAGE_STEP_KEYWORDS,
) -> GateTwoOutcome:
    """Score the checkpoint's game-disjoint combats, route each keyword, and
    report the routing (FR-119 – FR-122), with the probe diff the same pass
    joins (FR-116)."""
    logger.info("gate 2: scoring the damage-step keywords on the game-disjoint stratum")
    probes = ProbeJoin()
    verdicts = keyword_verdicts(
        gate_two_records(
            context.main.provenance, shards=context.shards[str(Stratum.GAME_DISJOINT)]),
        context.main_runnable, rows, probes,
    )
    return GateTwoOutcome(evaluate_gate_two(verdicts), verdicts, probes.checks(rows))


def keyword_verdicts(
    records: Iterable,
    load: Callable[[list], Runnable],
    rows: tuple[DamageStepKeyword, ...] = DAMAGE_STEP_KEYWORDS,
    probes: ProbeJoin | None = None,
) -> list[KeywordVerdict]:
    """Score the eight keywords over ``records`` and route each one.

    ``load`` turns a few records into the checkpoint ready to run, its batcher
    measured from them. Nothing is loaded when there is no combat record:
    every keyword is then under-sampled at n=0. ``probes`` is handed on to
    :func:`score_keywords`.
    """
    records = iter(records)
    head = list(islice(records, SLOT_WIDTH_SAMPLE))
    if not head:
        scores = {row.keyword: KeywordScore() for row in rows}
    else:
        scores = score_keywords(chain(head, records), rows, load(head), probes)
    return [evaluate_keyword(row, scores[row.keyword]) for row in rows]
