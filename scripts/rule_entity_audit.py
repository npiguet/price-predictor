"""Audit where rule tags' entities fall against where their rules' outputs train (feature 025).

A rule tag (``RuleTag``) names entities in two roles (research R1):
condition entities, what the rule's condition reads, and outcome entities,
where its outcome falls. The hard rule mask trains an added copy's affected
output at both; the control score's rule tests read each of the rule's
effective outputs at the outcome entities. This script measures how often a
rule's map outputs are actually trained at the outcome entities its tags
name, against its condition entities, the record's other entities and its
affected set, and marks which outputs the manifest found effective.

Tagging is ``tag_record`` over the catalogue's detectors, run once per
detector family (one ``DetectorIndex`` per family, cut from the catalogue's)
so a rule declared in several families is reported per family. A record is
read once, deduplicated by ``record_id`` across the strata. "Supervised" is
the per-entity target training reads (``derive_targets``, unmasked): an
entity with targets, the field present (written or silent under its scope and
the record's sampling class) and, for an affected-only field, the entity
affected.
"Changed" is supervised at a value other than the field's silent one (any
written value for a field with none). Verdict, global and created-objects
outputs are record-level and reported per record.

    python -u scripts/rule_entity_audit.py \\
        --corpus output/effects/corpus-gen3-pilot3 \\
        --output output/effects/reports/rule-entity-audit
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from _lib.csvio import write_csv

from effects.domain.aux_head_targets import (
    created_objects_targets,
    global_targets,
    supervises_created_objects,
    verdict_targets,
)
from effects.domain.default_paths import DEFAULT_CARDS_FOLDER_PATHS
from effects.domain.effect_targets import RecordTargets, derive_targets
from effects.domain.output_layout import (
    CREATED_OBJECT_SLOTS,
    CREATED_SLOT_WIDTH,
    FIELDS_BY_NAME,
    GLOBAL_LAYOUT,
    READINGS,
    VERDICT_LAYOUT,
    CreatedSlot,
    FieldSpec,
    output_fields,
)
from effects.domain.records import EffectRecord
from effects.domain.rule_detectors import DetectorIndex, RuleTag, tag_record
from effects.domain.rule_mask import AFFECTED_OUTPUT, CREATED_OBJECTS_OUTPUT
from effects.domain.stratum_placement import rule_test_eligible

logger = logging.getLogger("rule_entity_audit")

#: The curated strata read by default: every distinct record once.
CORPUS_STRATA = ("training", "validation/card-disjoint", "validation/game-disjoint")

ACT = "[ACT]"
#: The three entity sets each per-entity output is measured over.
TAGGED, CONDITION, OTHER, AFFECTED = "outcome", "condition", "other", "affected"
SETS = (TAGGED, CONDITION, OTHER, AFFECTED)

#: How an output is read: at entities (a per-entity field or the affected output), at
#: the record (verdict, global, created objects), or by no shipped head.
ENTITY, AFFECTED_LEVEL, RECORD, UNREAD = "entity", "affected", "record", "unread"


def output_level(output: str) -> str:
    if output == AFFECTED_OUTPUT:
        return AFFECTED_LEVEL
    if output in FIELDS_BY_NAME or output in READINGS:
        return ENTITY
    if _is_record_level(output):
        return RECORD
    return UNREAD


def _is_record_level(output: str) -> bool:
    """Created objects, or a verdict or global head output."""
    return (output == CREATED_OBJECTS_OUTPUT or output in VERDICT_LAYOUT.by_name
            or output in GLOBAL_LAYOUT.by_name)


def output_need(output: str) -> str:
    """The kind of entity an output is read at: a per-entity field's scope,
    ``entity`` for the affected output, ``record`` for a record-level head."""
    level = output_level(output)
    if level == ENTITY:
        return f"entity:{FIELDS_BY_NAME[output_fields(output)[0]].scope.value}"
    return {AFFECTED_LEVEL: "entity:any", RECORD: "record", UNREAD: "unread"}[level]


def entity_kind(record: EffectRecord, ref: str) -> str:
    """What one tagged ref is: ``[ACT]``, a player, a card by zone, or a ref
    the snapshot does not hold."""
    if ref == ACT:
        return "act"
    if any(player.id == ref for player in record.state.players):
        return "player"
    entity = record.state.entity(ref)
    if entity is None:
        return "off-snapshot"
    return f"card:{(entity.zone or 'unknown').lower()}"


def universe(record: EffectRecord) -> tuple[str, ...]:
    """Every per-entity target the record has a slot for: its cards and players."""
    return (*(e.id for e in record.state.entities), *(p.id for p in record.state.players))


def _differs(spec: FieldSpec, value) -> bool:
    if spec.silent is None:
        return True
    if isinstance(value, list):
        return any(float(v) != spec.silent for v in value)
    return float(value) != spec.silent


@dataclass(frozen=True, slots=True)
class Reading:
    """One output at one entity: whether training reads a target there,
    whether that target moved, and whether a rule test reads the
    affected-only field's zero at an unaffected entity there (affected output
    trained, entity not affected)."""

    supervised: bool
    changed: bool
    affected_zero: bool = False


def entity_reading(targets: RecordTargets, output: str, ref: str, on_board: bool) -> Reading:
    """``output`` (a per-entity field or the affected output) at ``ref``, as training reads it."""
    entry = targets.get(ref) if on_board else None
    if output == AFFECTED_OUTPUT:
        return _affected_reading(targets, entry, on_board)
    # A per-colour mana reading is supervised, and moved, where mana_changed is.
    return _field_reading(targets, FIELDS_BY_NAME[output_fields(output)[0]], entry, on_board)


def _affected_reading(targets: RecordTargets, entry, on_board: bool) -> Reading:
    """The affected output at one entity: trained wherever the record trains it."""
    supervised = on_board and targets.trains_affected
    return Reading(supervised, supervised and entry is not None and entry.affected)


def _field_reading(targets: RecordTargets, spec: FieldSpec, entry, on_board: bool) -> Reading:
    """A per-entity field at one entity (``entry`` None where it has no targets)."""
    affected = entry is not None and entry.affected
    affected_zero = _reads_unaffected_zero(targets, spec, on_board, affected)
    if entry is None:
        return Reading(False, False, affected_zero)
    value = entry.supervised(spec)
    if value is None or _unaffected_and_affected_only(spec, affected):
        return Reading(False, False, affected_zero)
    return Reading(True, _differs(spec, value))


def _reads_unaffected_zero(targets: RecordTargets, spec: FieldSpec, on_board: bool,
                           affected: bool) -> bool:
    """A rule test reads the affected-only field's zero at an unaffected entity:
    affected output trained, entity unaffected."""
    return on_board and spec.affected_only and targets.trains_affected and not affected


def _unaffected_and_affected_only(spec: FieldSpec, affected: bool) -> bool:
    return spec.affected_only and not affected


def record_reading(record: EffectRecord, output: str) -> Reading:
    """A record-level output: whether the record supervises it, and whether
    its target is non-zero (a categorical's class other than the first)."""
    if output == CREATED_OBJECTS_OUTPUT:
        if not supervises_created_objects(record):
            return Reading(False, False)
        target, _known = created_objects_targets(record)
        present = any(target[slot * CREATED_SLOT_WIDTH + CreatedSlot.PRESENT]
                      for slot in range(CREATED_OBJECT_SLOTS))
        return Reading(True, bool(present))
    layout, derive = ((VERDICT_LAYOUT, verdict_targets) if output in VERDICT_LAYOUT.by_name
                      else (GLOBAL_LAYOUT, global_targets))
    row = derive(record)
    if row is None:
        return Reading(False, False)
    values, mask = row
    if not mask[layout.index[output]]:
        return Reading(False, False)
    first, last = layout.target_slices[output]
    return Reading(True, any(float(v) != 0 for v in values[first:last]))


# ── tallies ─────────────────────────────────────────────────────────────


@dataclass
class SetTally:
    pairs: int = 0
    supervised: int = 0
    changed: int = 0
    affected_zero: int = 0

    def add(self, reading: Reading) -> None:
        self.pairs += 1
        self.supervised += reading.supervised
        self.changed += reading.changed
        self.affected_zero += reading.affected_zero


@dataclass
class OutputTally:
    sets: dict[str, SetTally] = field(default_factory=lambda: {s: SetTally() for s in SETS})
    #: Records whose output changed at some entity, at a tagged one, and at
    #: an untagged one.
    changed_anywhere: int = 0
    changed_at_tagged: int = 0
    changed_at_other: int = 0
    #: Record-level outputs.
    record_supervised: int = 0
    record_changed: int = 0

    def count_record(self, reading: Reading) -> None:
        self.record_supervised += reading.supervised
        self.record_changed += reading.changed

    def count_entities(self, entities: TagEntities, output: str) -> None:
        """``output`` at each entity of one tag's four sets."""
        hit = self._count_set(TAGGED, (entities.at(output, ref) for ref in entities.tagged))
        self._count_set(CONDITION, (entities.at(output, ref) for ref in entities.condition))
        elsewhere = self._count_set(
            OTHER, (entities.on_board_at(output, ref) for ref in entities.others))
        self._count_set(
            AFFECTED, (entities.on_board_at(output, ref) for ref in entities.affected))
        self.changed_anywhere += hit or elsewhere
        self.changed_at_tagged += hit
        self.changed_at_other += elsewhere

    def _count_set(self, name: str, readings: Iterable[Reading]) -> bool:
        """Adds ``readings`` to set ``name``; whether any of them changed."""
        changed = False
        held = self.sets[name]
        for reading in readings:
            held.add(reading)
            changed |= reading.changed
        return changed

    def count(self, record: EffectRecord, output: str, entities: TagEntities) -> None:
        """One tag's reading of ``output``, at the level a head reads it."""
        level = output_level(output)
        if level == RECORD:
            self.count_record(record_reading(record, output))
            return
        if level == UNREAD:
            return
        self.count_entities(entities, output)


@dataclass
class RuleTally:
    """One (rule, family, polarity)."""

    records: int = 0
    #: Tags naming no outcome entity, and no entity in either role.
    empty: int = 0
    empty_both: int = 0
    forks: int = 0
    eligible: int = 0
    eligible_empty: int = 0
    kinds: Counter = field(default_factory=Counter)
    condition_kinds: Counter = field(default_factory=Counter)
    outputs: dict[str, OutputTally] = field(default_factory=lambda: defaultdict(OutputTally))

    def count_tag(self, record: EffectRecord, tag: RuleTag, entities: TagEntities) -> None:
        """One tag's roles: empty roles, forks, eligibility and entity kinds."""
        tagged, condition = entities.tagged, entities.condition
        eligible = rule_test_eligible(record, tag)
        self.records += 1
        self.empty += not tagged
        self.empty_both += not tagged and not condition
        self.forks += bool(record.fork)
        self.eligible += eligible
        self.eligible_empty += eligible and not tagged
        self.kinds.update(entity_kind(record, ref) for ref in tagged)
        self.condition_kinds.update(entity_kind(record, ref) for ref in condition)


@dataclass(frozen=True, slots=True)
class TagEntities:
    """One tag's entities in the record: its outcome (``tagged``) and
    condition entities, the board's entities in neither role, and the
    record's affected set, with the targets they are read against."""

    targets: RecordTargets
    on_board: frozenset[str]
    tagged: tuple[str, ...]
    condition: tuple[str, ...]
    others: list[str]
    affected: list[str]

    def at(self, output: str, ref: str) -> Reading:
        """``output`` at a tagged ref, which may lie off the board."""
        return entity_reading(self.targets, output, ref, ref in self.on_board)

    def on_board_at(self, output: str, ref: str) -> Reading:
        return entity_reading(self.targets, output, ref, True)


class Board:
    """One record's per-entity slots, its targets derived on first use."""

    def __init__(self, record: EffectRecord) -> None:
        self.record = record
        self.refs = universe(record)
        self.on_board = frozenset(self.refs)
        self._targets: RecordTargets | None = None

    @property
    def targets(self) -> RecordTargets:
        if self._targets is None:
            self._targets = derive_targets(self.record)
        return self._targets

    def entities_of(self, tag: RuleTag) -> TagEntities:
        targets = self.targets
        tagged = tuple(dict.fromkeys(tag.outcome))
        condition = tuple(dict.fromkeys(tag.condition))
        tagged_set = frozenset(tagged) | frozenset(condition)
        others = [ref for ref in self.refs if ref not in tagged_set]
        affected = [ref for ref in self.refs
                    if (entry := targets.get(ref)) is not None and entry.affected]
        return TagEntities(targets, self.on_board, tagged, condition, others, affected)


Key = tuple[str, str, str]


@dataclass
class Audit:
    rule_outputs: Mapping[str, tuple[str, ...]]
    tallies: dict[Key, RuleTally] = field(default_factory=lambda: defaultdict(RuleTally))
    #: Added copies per drawn rule, and those carrying no ``rule_entities``.
    added_copies: Counter = field(default_factory=Counter)
    added_empty: Counter = field(default_factory=Counter)
    added_empty_both: Counter = field(default_factory=Counter)
    #: ``rule -> effective outputs`` from the manifest, where it records them.
    effective: Mapping[str, tuple[str, ...]] | None = None
    records: int = 0

    def note_copy(self, record: EffectRecord) -> None:
        curation = record.curation
        if curation is None or not curation.is_added:
            return
        self.added_copies[curation.drawn_rule] += 1
        if not curation.outcome_entities:
            self.added_empty[curation.drawn_rule] += 1
        if not curation.rule_entities:
            self.added_empty_both[curation.drawn_rule] += 1

    def add(self, record: EffectRecord, tags: Iterable[tuple[str, RuleTag]]) -> None:
        """One distinct record and its ``(family, tag)`` pairs."""
        self.records += 1
        board = Board(record)
        for family, tag in tags:
            outputs = self.rule_outputs.get(tag.rule)
            if outputs is not None:
                self._add_tag(board, family, tag, outputs)

    def _add_tag(self, board: Board, family: str, tag: RuleTag,
                 outputs: tuple[str, ...]) -> None:
        entities = board.entities_of(tag)
        tally = self.tallies[(tag.rule, family, str(tag.polarity))]
        tally.count_tag(board.record, tag, entities)
        for output in outputs:
            tally.outputs[output].count(board.record, output, entities)


# ── tagging, per family ─────────────────────────────────────────────────


def family_indexes(index: DetectorIndex) -> dict[str, DetectorIndex]:
    """The catalogue's index cut into one index per detector family."""
    cut: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for kind, found in index.by_kind.items():
        for entry in found:
            cut[entry[1].family][kind].append(entry)
    return {family: DetectorIndex({kind: tuple(v) for kind, v in by_kind.items()},
                                  index.declared_rules)
            for family, by_kind in sorted(cut.items())}


def family_tagger(indexes: Mapping[str, DetectorIndex], lines) -> Callable[
        [EffectRecord], list[tuple[str, RuleTag]]]:
    def tag(record: EffectRecord) -> list[tuple[str, RuleTag]]:
        return [(family, found) for family, index in indexes.items()
                for found in tag_record(record, index, lines).tags]
    return tag


# ── reading ─────────────────────────────────────────────────────────────


def corpus_dirs(corpus: Path) -> list[Path]:
    return [corpus / stratum for stratum in CORPUS_STRATA if (corpus / stratum).is_dir()]


def distinct_records(dirs: Iterable[Path], on_copy: Callable[[EffectRecord], None]
                     ) -> Iterator[EffectRecord]:
    """Every record under ``dirs`` once by ``record_id``; ``on_copy`` sees every copy."""
    seen: set[str] = set()
    for record in _every_copy(dirs):
        on_copy(record)
        if record.record_id in seen:
            continue
        seen.add(record.record_id)
        yield record


def _every_copy(dirs: Iterable[Path]) -> Iterator[EffectRecord]:
    """Every record of every shard under ``dirs``, in order."""
    from effects.infrastructure.shard_io import iter_shards, read_shard

    for directory in dirs:
        shards = iter_shards(directory)
        logger.info("Reading %d shard(s) under %s", len(shards), directory)
        for shard in shards:
            yield from read_shard(shard)


# ── reports ─────────────────────────────────────────────────────────────


def _share(n: int, d: int) -> str:
    return f"{n / d:.4f}" if d else ""


CSV_COLUMNS = (
    "rule", "family", "polarity", "output", "effective", "level", "need", "records",
    "empty_outcome_share", "empty_both_share",
    "fork_records", "eligible_records", "eligible_empty_share",
    "outcome_pairs", "outcome_supervised", "outcome_changed", "outcome_affected_zero",
    "condition_pairs", "condition_supervised", "condition_changed",
    "other_pairs", "other_supervised", "other_changed",
    "affected_pairs", "affected_supervised", "affected_changed",
    "records_changed_anywhere", "hit_rate", "other_hit_rate", "record_supervised",
    "record_changed",
)


def csv_rows(audit: Audit) -> Iterator[dict]:
    for key, tally in sorted(audit.tallies.items()):
        for output in audit.rule_outputs[key[0]] or ("",):
            yield _csv_row(audit, key, tally, output)


def _csv_row(audit: Audit, key: Key, tally: RuleTally, output: str) -> dict:
    """One (rule, family, polarity) row for one of the rule's outputs."""
    rule, family, polarity = key
    counted = tally.outputs.get(output)
    row = {"rule": rule, "family": family, "polarity": polarity, "output": output,
           "level": output_level(output) if output else "",
           "need": output_need(output) if output else "",
           "effective": _effective_mark(audit, rule, output),
           "records": tally.records,
           "empty_outcome_share": _share(tally.empty, tally.records),
           "empty_both_share": _share(tally.empty_both, tally.records),
           "fork_records": tally.forks, "eligible_records": tally.eligible,
           "eligible_empty_share": _share(tally.eligible_empty, tally.eligible)}
    if counted is not None:
        row.update(_counted_columns(counted, tally, row["level"]))
    return row


def _counted_columns(counted: OutputTally, tally: RuleTally, level: str) -> dict:
    """The columns of an output the tags counted: per entity set, then per record."""
    row = {}
    for name in SETS:
        held = counted.sets[name]
        row[f"{name}_pairs"] = held.pairs
        row[f"{name}_supervised"] = _share(held.supervised, held.pairs)
        row[f"{name}_changed"] = _share(held.changed, held.pairs)
    row["outcome_affected_zero"] = _share(counted.sets[TAGGED].affected_zero,
                                     counted.sets[TAGGED].pairs)
    row["records_changed_anywhere"] = counted.changed_anywhere
    row["hit_rate"] = _share(counted.changed_at_tagged, counted.changed_anywhere)
    row["other_hit_rate"] = _share(counted.changed_at_other, counted.changed_anywhere)
    if level == RECORD:
        row["record_supervised"] = _share(counted.record_supervised, tally.records)
        row["record_changed"] = _share(counted.record_changed, tally.records)
    return row


def _effective_mark(audit: Audit, rule: str, output: str) -> str:
    """``yes``/``no`` where the manifest records effective outputs, else blank."""
    if audit.effective is None or not output:
        return ""
    return "yes" if output in audit.effective.get(rule, ()) else "no"


@dataclass(frozen=True, slots=True)
class Miss:
    """One (rule, family, polarity)'s per-entity outputs, summarized."""

    rule: str
    family: str
    polarity: str
    records: int
    empty: float
    #: Tags a rule test may draw (``rule_test_eligible``).
    eligible: int
    #: Mean over per-entity outputs (the affected output excluded) of each set's supervised share.
    tagged: float
    other: float
    affected: float
    #: Mean hit rate over outputs that moved in some record; None when none did.
    hit: float | None
    outputs: str


def misses(audit: Audit) -> list[Miss]:
    found = []
    for (rule, family, polarity), tally in audit.tallies.items():
        fields = [o for o in audit.rule_outputs[rule] if output_level(o) == ENTITY]

        def mean(name: str, outputs=fields, tally=tally) -> float:
            shares = [tally.outputs[o].sets[name].supervised / tally.outputs[o].sets[name].pairs
                      for o in outputs if tally.outputs[o].sets[name].pairs]
            return sum(shares) / len(shares) if shares else float("nan")

        hits = [tally.outputs[o].changed_at_tagged / tally.outputs[o].changed_anywhere
                for o in fields if tally.outputs[o].changed_anywhere]
        found.append(Miss(
            rule, family, polarity, tally.records, tally.empty / tally.records, tally.eligible,
            mean(TAGGED), mean(OTHER), mean(AFFECTED),
            sum(hits) / len(hits) if hits else None,
            "  ".join(_output_detail(o, tally, _effective_mark(audit, rule, o))
                      for o in audit.rule_outputs[rule])))
    return found


def _output_detail(output: str, tally: RuleTally, effective: str = "") -> str:
    """One output of one row: ``t`` supervised/changed at the outcome
    entities (``z`` the share a rule test reads as the affected-only
    field's zero at an unaffected entity), ``c`` supervised at the condition entities, ``a`` the
    same over the affected set, ``h`` the share of records whose output
    moved that moved at an outcome entity and ``o`` at another; a
    record-level output's ``r`` supervised/non-zero per record. A name
    prefixed ``~`` is not among the rule's effective outputs."""
    level = output_level(output)
    counted = tally.outputs.get(output)
    name = f"~{output}" if effective == "no" else output
    if level == UNREAD or counted is None:
        return f"{name}[unread]"
    if level == RECORD:
        return (f"{name}[r{_pct(_ratio(counted.record_supervised, tally.records)).strip()}/"
                f"{_pct(_ratio(counted.record_changed, tally.records)).strip()}]")
    tagged, affected = counted.sets[TAGGED], counted.sets[AFFECTED]
    condition = counted.sets[CONDITION]
    moved = counted.changed_anywhere
    return (f"{name}[t{_pct(_ratio(tagged.supervised, tagged.pairs)).strip()}/"
            f"{_pct(_ratio(tagged.changed, tagged.pairs)).strip()}"
            f" z{_pct(_ratio(tagged.affected_zero, tagged.pairs)).strip()}"
            f" c{_pct(_ratio(condition.supervised, condition.pairs)).strip()}"
            f" a{_pct(_ratio(affected.supervised, affected.pairs)).strip()}/"
            f"{_pct(_ratio(affected.changed, affected.pairs)).strip()}"
            f" h{_pct(_ratio(counted.changed_at_tagged, moved)).strip()}"
            f" o{_pct(_ratio(counted.changed_at_other, moved)).strip()} n{moved}]")


def _ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def _pct(value: float | None) -> str:
    if value is None or value != value:
        return "   -"
    return f"{100 * value:4.0f}"


def summary_lines(audit: Audit, verdicts: Mapping[str, str]) -> list[str]:
    return [*_legend_lines(audit), *_family_lines(audit), *_several_families_lines(audit),
            *_added_copy_lines(audit, verdicts), *_effective_lines(audit)]


def _legend_lines(audit: Audit) -> list[str]:
    return [f"{audit.records} distinct records; {len(audit.tallies)} (rule, family, polarity) "
             "rows over trained rules.",
             "Shares in percent. empty = tags naming no outcome entity. tag/oth/aff = mean "
             "over the rule's per-entity outputs (affected output excluded) of the share of "
             "(record, entity) pairs supervised at the outcome entities / the entities in "
             "neither role / the affected set; hit = mean over those outputs of the share of "
             "records whose output changed somewhere that changed at an outcome entity. Ranked "
             "by hit, then tag, ascending (worst first).",
             "Per output: t supervised/changed at outcome pairs, z share of outcome pairs a "
             "rule test reads as the affected-only field's zero at an unaffected entity "
             "(affected output trained, entity unaffected), c supervised at condition pairs, "
             "a supervised/changed over the affected set, h/o share of the n records where "
             "the output changed that changed at an outcome / another entity; record-level "
             "outputs r supervised/non-zero per record; ~ marks an output the manifest does "
             "not count effective."]


@dataclass
class FamilyCounts:
    """Per detector family: the kinds of its outcome and condition entities,
    and the entity kinds its rules' outputs need."""

    kinds: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    conditions: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    needs: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    @classmethod
    def of(cls, audit: Audit) -> FamilyCounts:
        counts = cls()
        for (rule, family, _), tally in audit.tallies.items():
            counts.kinds[family].update(tally.kinds)
            counts.conditions[family].update(tally.condition_kinds)
            if tally.empty:
                counts.kinds[family]["(none)"] += tally.empty
            if tally.empty_both:
                counts.conditions[family]["(neither role)"] += tally.empty_both
            counts.needs[family].update(output_need(o) for o in audit.rule_outputs[rule])
        return counts


def _family_lines(audit: Audit) -> list[str]:
    """One block per detector family, its rows worst first."""
    by_family: dict[str, list[Miss]] = defaultdict(list)
    for miss in misses(audit):
        by_family[miss.family].append(miss)
    counts = FamilyCounts.of(audit)
    lines: list[str] = []
    for family in sorted(by_family):
        lines += _family_block(family, by_family[family], counts)
    return lines


def _family_block(family: str, rows: list[Miss], counts: FamilyCounts) -> list[str]:
    lines = ["", f"== {family}: {len({m.rule for m in rows})} rules, "
                 f"{sum(m.records for m in rows)} tags",
             "  outcome kinds: " + _most_common(counts.kinds[family]),
             "  condition kinds: " + _most_common(counts.conditions[family]),
             "  outputs need: " + _most_common(counts.needs[family]),
             f"  {'rule':12s} {'pol':13s} {'recs':>6s} {'elig':>6s} {'empty':>5s} "
             f"{'tag':>4s} {'oth':>4s} {'aff':>4s} {'hit':>4s}  outputs"]
    rows.sort(key=_miss_rank)
    lines += [_miss_line(m) for m in rows]
    return lines


def _most_common(counted: Counter) -> str:
    return ", ".join(f"{k} {n}" for k, n in counted.most_common())


def _miss_rank(m: Miss) -> tuple:
    """Worst first: by hit, then tag; an undefined share last."""
    return (m.hit if m.hit is not None else 2.0, m.tagged if m.tagged == m.tagged else 2.0,
            m.rule)


def _miss_line(m: Miss) -> str:
    return (f"  {m.rule:12s} {m.polarity:13s} {m.records:6d} {m.eligible:6d} "
            f"{_pct(m.empty):>5s} {_pct(m.tagged)} {_pct(m.other)} "
            f"{_pct(m.affected)} {_pct(m.hit)}  {m.outputs}")


def _several_families_lines(audit: Audit) -> list[str]:
    families_of: dict[str, set] = defaultdict(set)
    for rule, family, _ in audit.tallies:
        families_of[rule].add(family)
    several = sorted(rule for rule, found in families_of.items() if len(found) > 1)
    return ["", f"Rules tagged by several families ({len(several)}): "
            + ", ".join(f"{r} [{'/'.join(sorted(families_of[r]))}]" for r in several)]


def _added_copy_lines(audit: Audit, verdicts: Mapping[str, str]) -> list[str]:
    lines = ["", "Added copies naming no outcome entity, by drawn rule (as built; "
             "the second count names no entity in either role):"]
    total = sum(audit.added_copies.values())
    empty = sum(audit.added_empty.values())
    both = sum(audit.added_empty_both.values())
    lines.append(f"  {empty} of {total} added copies; {both} in neither role")
    for rule, n in audit.added_empty.most_common():
        lines.append(f"  {rule:12s} {n:5d} {audit.added_empty_both[rule]:5d} of "
                     f"{audit.added_copies[rule]:5d}  [{verdicts.get(rule, '?')}] "
                     f"{','.join(audit.rule_outputs.get(rule, ()))}")
    return lines


def _effective_lines(audit: Audit) -> list[str]:
    """How many trained rules keep all, some or none of their outputs effective."""
    if audit.effective is None:
        return []
    trained = [rule for rule in audit.rule_outputs]
    full = sum(1 for r in trained if audit.effective.get(r, ()) == audit.rule_outputs[r])
    none = sorted(r for r in trained if not audit.effective.get(r, ()))
    return ["", f"Effective outputs over {len(trained)} trained rules: {full} full, "
            f"{len(trained) - full - len(none)} partial, {len(none)} none:",
            "  " + ", ".join(none)]


#: Why a family's records carry no output of a kind, for the unsupported list.
_FAMILY_REASONS = {
    "trigger_mode": "a trigger record supervises `trigger_fired` alone; what the trigger "
                    "does arrives as its resolution's record",
    "resolution_outcome": "the tagged record is the cost half, which holds no events",
    "verdict_bit": "a decision record supervises its verdict and target legality alone",
    "legality_membership": "a playability record supervises the legality fields alone",
    "continuous_contribution": "a continuous record supervises P/T, keyword, type and colour "
                               "changes alone",
    "rewrite_event": "a rewrite that ran another ability carries no per-entity target",
}


def unsupported_lines(audit: Audit, corpus: str) -> list[str]:
    """``rules/UNSUPPORTED-OUTPUTS.md``: per trained rule, the map outputs no
    tagged record carries (the manifest's effective outputs lack them), with
    the families that tag the rule and why their records cannot carry it."""
    families: dict[str, set[str]] = defaultdict(set)
    records: Counter = Counter()
    for (rule, family, _), tally in audit.tallies.items():
        families[rule].add(family)
        records[rule] += tally.records
    effective = audit.effective or {}
    rows = []
    for rule in sorted(audit.rule_outputs, key=_rule_order):
        missing = [o for o in audit.rule_outputs[rule] if o not in effective.get(rule, ())]
        if not missing:
            continue
        found = sorted(families.get(rule, ()))
        reasons = "; ".join(_FAMILY_REASONS[f] for f in found if f in _FAMILY_REASONS) or (
            "its tagged records never supervise it at the tag's outcome entities"
            if found else "no record of the curated corpus is tagged with it (tagged only on "
                          "`turn_action` records, which no stratum holds, or a protection rule "
                          "drawn for copies alone)")
        rows.append(f"| {rule} | {', '.join(missing)} | "
                    f"{', '.join(effective.get(rule, ())) or '(none)'} | "
                    f"{', '.join(found) or '(untagged)'} | {records[rule]} | {reasons} |")
    return [
        "# Map outputs no tagged record carries",
        "",
        "Input for the T124 map rerun. For each trained rule of `rules/heads/`, the outputs its "
        "map entry names that none of its tagged records carries, so `build-corpus` leaves them "
        "out of the rule's effective outputs and neither the rule mask nor the rule tests read "
        "them (research R1, FR-060a). A rule whose every output is listed has no effective "
        "output and is named untested by the selection-set freeze.",
        "",
        f"Measured on `{corpus}` with `scripts/rule_entity_audit.py --unsupported`; the "
        "tagged-record count is summed over the families that tag the rule.",
        "",
        "| rule | outputs not carried | effective outputs | tagged by | tagged records | why |",
        "|---|---|---|---|---|---|",
        *rows,
    ]


def _rule_order(rule: str):
    import re

    m = re.match(r"(\d+)\.(\d+)([a-z]*)", rule)
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (0, 0, rule)


# ── entry point ─────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, required=True,
                        help="A curated corpus; its strata and manifest are read")
    parser.add_argument("--records-dir", type=Path, default=None,
                        help="A raw records directory instead of the corpus's strata "
                             "(the rule map still comes from --manifest)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="The manifest whose rule_map is read (default: the corpus's)")
    parser.add_argument("--rules-dir", type=Path, default=Path("rules"))
    parser.add_argument("--cards-folder", dest="cards_folders", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unsupported", type=Path, default=None,
                        help="Also write the list of map outputs no tagged record carries "
                             "(needs a manifest recording effective outputs)")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    return run_script(
        args.output, lambda: _run(args),
        ScriptRun(
            script=__file__, argv=argv,
            inputs=[args.manifest or args.corpus / "manifest.json",
                    args.records_dir or args.corpus, args.rules_dir,
                    *(args.cards_folders or ())],
        ),
    )


def _run(args: argparse.Namespace) -> int:
    from effects.infrastructure.converted_trees import SourceTrees, process_sidecars
    from effects.infrastructure.rules_catalogue_io import load_scenarios

    started = time.monotonic()
    manifest = json.loads((args.manifest or args.corpus / "manifest.json").read_text("utf-8"))
    verdicts = {rule: entry.get("verdict", "") for rule, entry in manifest["rule_map"].items()}
    altered_card = manifest.get("altered_card_scripts") or None
    roots = SourceTrees.of(args.cards_folders or DEFAULT_CARDS_FOLDER_PATHS,
                           altered_card).sidecar_roots()
    indexes = family_indexes(DetectorIndex.of(load_scenarios(args.rules_dir)))
    tag = family_tagger(indexes, process_sidecars(roots))
    audit = _manifest_audit(manifest)
    dirs = [args.records_dir] if args.records_dir else corpus_dirs(args.corpus)
    for n, record in enumerate(distinct_records(dirs, audit.note_copy), 1):
        audit.add(record, tag(record))
        _log_progress(n, started)
    _write_reports(args, audit, verdicts, started)
    return 0


def _manifest_audit(manifest: Mapping) -> Audit:
    """An empty audit of the manifest's trained rules and effective outputs."""
    trained = {rule: tuple(entry.get("outputs", ())) for rule, entry in
               manifest["rule_map"].items() if entry.get("verdict") == "trained"}
    effective = manifest.get("effective_outputs")
    return Audit(trained, effective={rule: tuple(outputs) for rule, outputs in
                                     effective.items()} if effective is not None else None)


def _log_progress(n: int, started: float) -> None:
    if n % 5000 == 0:
        logger.info("Audited %d records (%.0f s)", n, time.monotonic() - started)


def _write_reports(args: argparse.Namespace, audit: Audit, verdicts: Mapping[str, str],
                   started: float) -> None:
    """``rule-outputs.csv`` and ``summary.txt``, and the unsupported list when asked."""
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rule-outputs.csv", csv_rows(audit), CSV_COLUMNS,
              extrasaction="ignore")
    lines = summary_lines(audit, verdicts)
    lines.append(f"\nRun time {time.monotonic() - started:.0f} s.")
    (args.output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.unsupported is not None and audit.effective is not None:
        args.unsupported.write_text(
            "\n".join(unsupported_lines(audit, args.corpus.as_posix())) + "\n",
            encoding="utf-8", newline="\n")
        print(f"Unsupported outputs written to {args.unsupported}")
    print(f"Written to {args.output}")


if __name__ == "__main__":
    sys.exit(main())
