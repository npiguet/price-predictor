"""The frozen selection set's halves, as a probing run reads and scores them
(FR-070, FR-074; research E1, E5; contracts/selection-set.md).

Every board-dependent probe of a run reads the records of one validation
stratum's games in one half, selection or reporting, as the frozen selection
set (``effects.domain.selection_set``) names them, and reports each half on
its own (story 8 acceptance 6). :func:`read_half` reads a half's games once,
each record once — a validation stratum holds repeated rows of one record
(added copies, FR-068a), and every reader here takes its first — and keeps
what the run's probes ask of it:

- the frozen probe items, relabelled where they were frozen
  (``labels.record_items``) so a trigger keeps its cause and an item its fold
  group, the label the frozen one;
- the frozen grids' records with their entities;
- the gen-3 probes' qualifying records (``conditions``, ``anthem``,
  ``target_restrictions``), at most ``per_game`` a game and ``limit`` a
  probe, by smallest ``crc32`` of record id;
- the sweeps' candidates (``sweeps.SweepSelector``), the trigger joins of the
  interaction pairs and the observed outcomes of the line labels.

:func:`score_grids` scores each frozen grid as the control score does: each
record's prediction in each cell against the rule's answer for that record
there, ``1 − MAE / B``.
:func:`score_rule_tests` scores a half's rule tests through the control
score's own scorer (``effects.application.control_score.score_half``), which
reads the half's records itself.

Nothing here does work at import time.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np

from effect_knowledge_probes import common, readout

#: Qualifying records each gen-3 probe reads per half, and from one game.
PROBE_RECORDS = 1000
PROBE_PER_GAME = 3


def load_selection(context, directory):
    """The selection set frozen for ``context``'s corpus under ``directory``
    (required); exits naming the file when it is missing,
    frozen against another corpus or edited."""
    from effects.domain.selection_set import (
        SelectionSetError,
        load_selection_set,
        selection_set_path,
    )

    path = selection_set_path(directory, context.corpus_digest)
    try:
        return load_selection_set(path, context.corpus_digest)
    except SelectionSetError as error:
        raise SystemExit(str(error)) from None


def distinct(records: Iterable) -> Iterator:
    """Each record's first row: a validation stratum or the training stratum
    repeats a record's row for every copy curation wrote of it, and a probe
    reads a record once (FR-070)."""
    seen: set[str] = set()
    for record in records:
        if record.record_id not in seen:
            seen.add(record.record_id)
            yield record


def half_records(context, stratum: str, games, record_ids=None) -> Iterator:
    """Every distinct record of ``games`` in ``stratum``, narrowed to
    ``record_ids``, in shard path order."""
    shards = context.stratum_shards(stratum)
    return distinct(record for _, record in common.read_games(shards, set(games), record_ids))


@dataclass
class Capped:
    """At most ``per_game`` values a game and ``limit`` in all, those of the
    smallest ``crc32`` of record id, so a rebuild keeping a record keeps it."""

    limit: int = PROBE_RECORDS
    per_game: int = PROBE_PER_GAME
    _games: dict[str, list[tuple[int, object]]] = field(default_factory=lambda: defaultdict(list))

    def add(self, record, value) -> None:
        kept = self._games[record.game_id]
        kept.append((common.stable_hash(record.record_id), value))
        if len(kept) > self.per_game:
            kept.sort(key=lambda pair: pair[0])
            del kept[self.per_game:]

    def values(self) -> list:
        every = sorted((pair for kept in self._games.values() for pair in kept),
                       key=lambda pair: pair[0])
        return [value for _, value in every[: self.limit]]


@dataclass
class HalfRead:
    """What one half of one validation stratum gives a probing run."""

    stratum: str
    half: str
    games: int = 0
    #: ``record_id -> RecordItem list`` of the frozen probe types the run reads.
    probe_items: dict[str, list] = field(default_factory=dict)
    #: ``grid -> [(record, entities)]``.
    grids: dict[str, list[tuple[object, tuple[str, ...]]]] = field(default_factory=dict)
    conditions: list = field(default_factory=list)
    anthem: list = field(default_factory=list)
    targeting: list = field(default_factory=list)
    #: ``sweep -> [row]``, chosen by ``sweeps.SweepSelector``.
    sweep_rows: dict = field(default_factory=dict)
    #: The records every probe above reads, by id.
    records: dict[str, object] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.stratum}/{self.half}"

    def probe_records(self) -> list:
        return [self.records[rid] for rid in self.probe_items]


@dataclass
class ReadSettings:
    """What :func:`read_half` collects besides the frozen items."""

    probe_types: frozenset[str]
    gen3_probes: bool = True
    sweeps: bool = True
    limit: int = PROBE_RECORDS
    per_game: int = PROBE_PER_GAME


@dataclass(frozen=True)
class HalfRequest:
    """One half of one validation stratum to read, with what reads it: the
    run's settings, the acting-text function, the keyword resolver
    (``None`` where no gen-3 probe is read) and the optional ``observe``
    callback that sees every distinct record (the line labels' observed
    outcomes, the interaction pairs' triggers)."""

    stratum: str
    half: str
    settings: ReadSettings
    acting_text: Callable
    keywords_of: Callable | None
    observe: Callable[[object], None] | None = None


def read_half(context, selection, request: HalfRequest) -> HalfRead:
    """Read one half of ``request.stratum`` once and keep what the run's
    probes ask of it; ``request.observe`` sees every distinct record."""
    return _HalfScan(context, selection, request).run()


def read_each(context, selection, chosen: Sequence[str],
              request_of: Callable[[str, str], HalfRequest]) -> Iterator[HalfRead]:
    """:func:`read_half` over the ``chosen`` halves of every stratum the
    selection set halves, strata in name order; ``request_of(stratum, half)``
    is asked right before each read."""
    for stratum in sorted(selection.halves):
        for half in chosen:
            yield read_half(context, selection, request_of(stratum, half))


def _frozen_probes(selection, request: HalfRequest) -> dict:
    """``record_id -> {(probe type, entity): frozen label}`` of the probe
    types the run reads."""
    frozen_probes: dict[str, dict[tuple[str, str | None], float]] = defaultdict(dict)
    by_type = selection.probes.get(request.stratum, {}).get(request.half, {})
    for probe_type, rows in by_type.items():
        if probe_type in request.settings.probe_types:
            for row in rows:
                frozen_probes[row.record_id][(probe_type, row.entity)] = row.label
    return frozen_probes


def _grid_rows(selection, request: HalfRequest) -> dict:
    """``record_id -> [(grid, entities)]`` of the half's frozen grids."""
    grid_rows: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    grids = selection.grids.get(request.stratum, {}).get(request.half, {})
    for name, grid in grids.items():
        for row in grid.records:
            grid_rows[row.record_id].append((name, row.entities))
    return grid_rows


class _HalfScan:
    """One pass over a half's distinct records, one method per step."""

    def __init__(self, context, selection, request: HalfRequest) -> None:
        from effect_knowledge_probes import labels, sweeps

        self.context, self.request = context, request
        settings = request.settings
        self.sidecars = context.sidecars()
        self.games = selection.halves.get(request.stratum, {}).get(request.half, ())
        self.read = HalfRead(request.stratum, request.half, games=len(self.games))
        self.frozen_probes = _frozen_probes(selection, request)
        self.grid_rows = _grid_rows(selection, request)
        self.join = labels.TriggerJoin()
        self.selector = sweeps.SweepSelector(self.sidecars) if settings.sweeps else None
        self.caps = {name: Capped(settings.limit, settings.per_game)
                     for name in ("conditions", "anthem", "targeting")}
        self.kept: dict[str, object] = {}

    def run(self) -> HalfRead:
        for record in half_records(self.context, self.request.stratum, self.games):
            self._take(record)
        self._probe_items()
        self._finish()
        return self.read

    def _take(self, record) -> None:
        self.join.observe(record)
        if self.request.observe is not None:
            self.request.observe(record)
        if self.selector is not None:
            self.selector.observe(record)
        self._keep_frozen(record)
        if self.request.settings.gen3_probes:
            self._cap_gen3(record)

    def _keep_frozen(self, record) -> None:
        rid = record.record_id
        if rid in self.frozen_probes or rid in self.grid_rows:
            self.kept[rid] = record
        for name, entities in self.grid_rows.get(rid, ()):
            self.read.grids.setdefault(name, []).append((record, entities))

    def _cap_gen3(self, record) -> None:
        from effect_knowledge_probes import anthem, conditions, target_restrictions

        found = conditions.record_items(record, self.sidecars, self.request.keywords_of)
        if found:
            self.caps["conditions"].add(record, found)
        chosen = anthem.chosen(record, self.sidecars)
        if chosen is not None:
            self.caps["anthem"].add(record, chosen)
        decision = target_restrictions.decision_items(record, self.sidecars)
        if decision is not None:
            self.caps["targeting"].add(record, (record, *decision))

    def _probe_items(self) -> None:
        from effect_knowledge_probes import labels

        joined = self.join.result()
        for rid, wanted in self.frozen_probes.items():
            record = self.kept.get(rid)
            if record is None:
                continue
            items = [item for item in labels.record_items(
                         record, self.sidecars, joined, self.request.acting_text)
                     if (item.target, item.entity) in wanted]
            # The frozen label is the item's: the freeze labelled the same record.
            items = [_relabelled(item, wanted[(item.target, item.entity)]) for item in items]
            if items:
                self.read.probe_items[rid] = items

    def _finish(self) -> None:
        read, caps = self.read, self.caps
        read.conditions = [item for found in caps["conditions"].values() for item in found]
        read.anthem = caps["anthem"].values()
        read.targeting = caps["targeting"].values()
        read.records = self.kept
        if self.selector is not None:
            read.sweep_rows = self.selector.result()
            self._read_sweep_records()

    def _read_sweep_records(self) -> None:
        wanted = {row["record_id"] for rows in self.read.sweep_rows.values() for row in rows}
        missing = wanted - set(self.kept)
        if missing:
            for record in half_records(self.context, self.request.stratum, self.games, missing):
                self.kept[record.record_id] = record


def _relabelled(item, label: float):
    from dataclasses import replace

    return item if item.label == label else replace(item, label=label)


# ── the grids ───────────────────────────────────────────────────────────


def grid_predictions(probe_model, name: str, record, entities: Sequence[str]) -> list[float]:
    """The model's answer in each cell of frozen grid ``name`` for one of its
    records, in the frozen cells' order: the cells the control score reads
    (``effects.domain.grid_edits.GridEdits``), each edited text read through
    the probe batcher's memo under its own key."""
    from effects.domain.grid_edits import GridEdits

    batcher = probe_model.batcher
    cells = GridEdits(batcher).cells(name, record, entities)
    for cell in cells:
        for edit in cell.texts:
            batcher.override_text(edit)
    (entity, name_read), = {(cell.entity, cell.readout) for cell in cells}
    return common.predict_all(probe_model, [cell.record for cell in cells],
                              readout.at_card(name_read, entity))


def score_grids(probe_model, selection, read: HalfRead) -> dict[str, dict]:
    """``{grid: {"records", "score", "mae", "baseline"}}`` for each frozen grid
    of the half: ``score`` is ``1 − MAE / B`` (NaN where the rule's answer is
    the same for every record in every cell), ``mae`` the mean absolute error
    of each record's prediction against its answer, ``baseline`` B."""
    from effects.domain.score_scales import grid_error, grid_mean_error, grid_score

    frozen = selection.grids.get(read.stratum, {}).get(read.half, {})
    out: dict[str, dict] = {}
    for name in sorted(read.grids):
        answers_of = frozen[name].record_answers()
        rows = [grid_predictions(probe_model, name, record, entities)
                for record, entities in read.grids[name]]
        # Cells by records, each record's predictions beside its own answers.
        predicted = np.array(rows, dtype=np.float64).T
        answers = np.array([answers_of[record.record_id] for record, _ in read.grids[name]],
                           dtype=np.float64).T
        out[name] = {
            "records": len(rows),
            "score": float(grid_score(predicted, answers)),
            "mae": float(grid_error(predicted, answers)),
            "baseline": float(grid_mean_error(answers)),
        }
    return out


# ── the rule tests ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class RuleTestScore:
    """One stratum's rule tests in one half: each rule's score, the rules and
    the ``rule/output`` names left out, and their mean, the ``component``."""

    rules: dict[str, float] = field(default_factory=dict)
    left_out: list[str] = field(default_factory=list)
    left_out_outputs: list[str] = field(default_factory=list)
    component: float = float("nan")

    def to_json(self) -> dict:
        return {"rules": dict(self.rules), "left_out": list(self.left_out),
                "left_out_outputs": list(self.left_out_outputs), "component": self.component}


def score_rule_tests(context, selection, probe_model, half: str) -> dict[str, RuleTestScore]:
    """``{stratum: RuleTestScore}`` for the frozen rule
    tests of ``half`` of every stratum the selection set halves, scored by the
    control score's own scorer (FR-073, FR-074): ``rules`` each rule's mean
    over the map's outputs a head reads of ``2·AUC − 1`` (``fires`` ranked
    above ``does_not_fire``, the category and direction read off the records'
    own targets), clipped below at −1; ``left_out`` the rules with no output
    a head reads, no output whose targets differ between the polarities, or no
    reading of both polarities; ``left_out_outputs`` the ``rule/output`` names
    of constant outputs of rules that keep others; ``component`` their mean,
    NaN with none. Each distinct record is read once, so no rule mask
    weighs anything here."""
    from effects.application.control_score import (
        ControlFlags,
        FrozenSelection,
        ScoredCheckpoint,
        score_half,
    )
    from effects.application.control_stratum import HalfScope
    from effects.application.freeze_selection_set import stratum_reader
    from effects.domain.selection_set import RULE_TESTS

    readers = {stratum: stratum_reader(context.stratum_shards(stratum))
               for stratum in selection.halves}
    scored = score_half(
        FrozenSelection(selection, readers),
        ScoredCheckpoint(probe_model.encoder, probe_model.predictor, probe_model.batcher,
                         context.manifest.effective_rule_outputs),
        ControlFlags(None, 0.5, 0.0), HalfScope(half, (RULE_TESTS,)))
    return {stratum: RuleTestScore(
                rules=dict(score.items.get(RULE_TESTS, {})),
                left_out=[name for name in score.left_out.get(RULE_TESTS, ()) if "/" not in name],
                left_out_outputs=[name for name in score.left_out.get(RULE_TESTS, ())
                                  if "/" in name],
                component=score.components[RULE_TESTS])
            for stratum, score in scored.strata.items()}


# ── the gen-3 probes of FR-074 ──────────────────────────────────────────


def score_gen3_probes(probe_model, read: HalfRead) -> dict[str, dict]:
    """The turn and step conditions, the anthem and the target-legality
    probes over one half's qualifying records."""
    from effect_knowledge_probes import anthem, conditions

    out: dict[str, dict] = {}
    if read.conditions:
        out["conditions"] = conditions.score(
            read.conditions, conditions.predict_items(probe_model, read.conditions))
    if read.anthem:
        rows = [row for record, found in read.anthem for row in anthem.items(record, found)]
        result = anthem.score(rows, anthem.predict_items(probe_model, rows))
        out["anthem"] = {**result, "records": len(read.anthem)}
    if read.targeting:
        out["target_legality"] = _target_legality(probe_model, read.targeting)
    return out


def _target_legality(probe_model, targeting: list) -> dict:
    """The target-legality probe's record count, pooled AUC and per-family
    AUCs of one half's qualifying records."""
    from effect_knowledge_probes import target_restrictions

    records = [row[0] for row in targeting]
    readings = target_restrictions.read_items(probe_model, records)
    families = target_restrictions.breakdowns(targeting, readings)["family"]
    names = target_restrictions.READOUTS
    return {
        "records": len(records),
        "auc": {name: _pooled_auc(families, name) for name in names},
        "by_family": {key: _family_auc(cell, names) for key, cell in sorted(families.items())},
    }


def _pooled_auc(families: dict, name: str) -> float:
    return float(common.auc([y for cell in families.values() for y in cell[name][0]],
                            [p for cell in families.values() for p in cell[name][1]]))


def _family_auc(cell: dict, names) -> dict:
    return {"items": len(cell[names[0]][0]),
            **{name: float(common.auc(*cell[name])) for name in names}}
