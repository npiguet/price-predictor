"""Predicted deaths when the anthem keeping damaged creatures alive is destroyed (FR-074).

    python scripts/effect_knowledge_probes/anthem.py CHECKPOINT [--records 400]
        [--shards 200] [--per-game 3]

A static that raises toughness ("creatures you control get +1/+1", "equipped creature
gets +1/+2") keeps a creature alive that has lethal damage marked without it. The model
reads the anthem as a line of its own, the creatures it reaches as that line's
``affected``, and each creature's toughness with the boost already in it; this probe asks
whether it knows what happens to them when the anthem goes. It takes real validation
resolutions and combat damage steps whose board holds such an anthem and at least one
creature it keeps alive that the record saw survive, and destroys the anthem: the
permanent leaves the board with every link naming it, and each creature it reached loses
its boost and the lines it granted. Rule 704.5f-g then decides each creature's death on
the edited board (``rule_outcomes.damage_lethal`` at no further damage): the state-based
check the record's effect half spans puts every creature whose marked damage reaches its
new toughness into the graveyard.

Every creature the anthem reached is an item twice, as collected (the rule: it
survives, as the record saw) and with the anthem destroyed (the rule's answer), read at
its slot as the predicted death. The report gives the AUC over every item against the
rule and the mean predicted death as collected, and after the edit where the rule kills
the creature and where it does not. Every other creature on the battlefield is an item
too, as collected and with the anthem destroyed, outside the AUC: the anthem never
reached it, so its predicted death should not move.

A second part reads records where the anthem leaves the battlefield in the record itself
(destroyed, exiled, bounced, or a lord dying in combat), on no edit. Forge writes the
boost each reached creature loses as its ``pt_change``, so the record's own targets are
the answer: a reached creature's toughness falls by the boost, an unreached one's stays.
The model sees each creature's toughness with the boost still in it, so only the
anthem's line and its links (``affects``, ``attached to``) tell it which creatures lose
it. Both parts run with the relations as trained, with none, and with ``affects`` or
``attached to`` alone removed (``relation_ablation.zeroed``).

Nothing here does work at import time.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

if __package__ in (None, ""):
    # Run by path: put scripts/ on the path so the suite imports as a package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effect_knowledge_probes import common, readout, record_walk, relation_ablation  # noqa: E402
from effect_knowledge_probes.vocabulary import Edit  # noqa: E402
from effects.domain.board_edits import BoardEdit  # noqa: E402
from effects.domain.rule_outcomes import damage_lethal  # noqa: E402
from effects.domain.script_text import params, root  # noqa: E402


@dataclass(frozen=True, slots=True)
class Anthem:
    """A permanent's own static raising the toughness of what it affects by
    a stated amount: ``boost`` is ``(power, toughness)``."""

    entity: str
    key: object
    boost: tuple[int, int]
    affected: tuple[str, ...]


def _literal(value: str | None) -> int:
    value = (value or "").strip()
    return int(value) if value.lstrip("+").isdigit() else 0


def _printed_static(line) -> bool:
    """A printed static line in force that affects something."""
    return bool(line.kind == "static" and not line.granted and line.keys
                and line.in_force and line.affected)


def _toughness_params(line, lines) -> dict | None:
    """The ``Continuous`` static's parameters when it adds toughness, else None."""
    sidecar = lines.line_or_none(line.keys[0])
    if sidecar is None or not sidecar.script_text:
        return None
    found = params(root(sidecar.script_text))
    if found.get("Mode") != "Continuous" or _literal(found.get("AddToughness")) <= 0:
        return None
    return found


def _reached_creatures(record, line, own: str) -> tuple[str, ...]:
    """The line's affected cards that are creatures with a power and toughness,
    the anthem's own permanent ``own`` left out: destroying the anthem takes it
    off the board, so it has no slot to read on the edited board."""
    def creature(ref) -> bool:
        card = record.state.entity(ref)
        return card is not None and card.is_creature and card.pt is not None

    return tuple(ref for ref in line.affected if ref != own and creature(ref))


def _line_anthem(record, entity, line, lines) -> Anthem | None:
    found = _toughness_params(line, lines)
    if found is None:
        return None
    affected = _reached_creatures(record, line, entity.id)
    if not affected:
        return None
    boost = (_literal(found.get("AddPower")), _literal(found.get("AddToughness")))
    return Anthem(entity.id, line.keys[0], boost, affected)


def _entity_anthems(record, entity, lines) -> list[Anthem]:
    found = (_line_anthem(record, entity, line, lines)
             for line in entity.lines if _printed_static(line))
    return [anthem for anthem in found if anthem is not None]


def anthems(record, lines) -> list[Anthem]:
    """Every in-force, printed static on the battlefield that adds a stated
    toughness to the creatures it affects, in board order."""
    out: list[Anthem] = []
    for entity in record.state.entities:
        if entity.on_battlefield:
            out += _entity_anthems(record, entity, lines)
    return out


def dies_without(record, anthem: Anthem, entity_id: str) -> bool:
    """Rule 704.5f-g on the board with ``anthem`` gone: whether the creature's
    marked damage reaches its toughness less the boost."""
    creature = record.state.entity(entity_id)
    return damage_lethal(creature.toughness - anthem.boost[1], creature.damage, 0)


def destroyed(record, anthem: Anthem):
    """``record`` with ``anthem``'s permanent gone and every creature it
    reached without its boost and without the lines it granted."""
    def unboosted(entity):
        pt = entity.pt
        boosts = (pt.boosts[0] - anthem.boost[0], pt.boosts[1] - anthem.boost[1])
        lines = tuple(line for line in entity.lines
                      if not (line.granted and anthem.key in line.keys))
        return replace(entity, pt=replace(pt, boosts=boosts), lines=lines)

    board = BoardEdit(record)
    for entity_id in anthem.affected:
        board = board.edit_entity(entity_id, unboosted)
    return board.remove_entity(anthem.entity).record


# ── which records qualify ───────────────────────────────────────────────


def _effect_half_or_combat(record) -> bool:
    """A non-fork, non-interventional resolution's effect half or combat damage step."""
    from effects.domain.records import RecordKind

    if record.fork or record.interventional:
        return False
    return record.kind is RecordKind.COMBAT or record.is_effect_half


def _kept_alive(record, anthem: Anthem) -> list[str]:
    """The creatures the anthem keeps alive that carry damage."""
    return [e for e in anthem.affected
            if record.state.entity(e).damage > 0 and dies_without(record, anthem, e)]


def _already_died(targets, anthem: Anthem) -> bool:
    """Whether the record already has one of the anthem's creatures dying."""
    from effects.domain.output_layout import ZONE_OUTCOMES, HeadField, ZoneOutcome

    died = ZONE_OUTCOMES.index(ZoneOutcome.TO_GRAVEYARD)
    return any(targets.get(e) is not None
               and targets[e].fields.get(HeadField.ZONE_OUTCOME) == died
               for e in anthem.affected)


def chosen(record, lines):
    """``(record, anthem)`` for the first anthem keeping a creature alive
    that the record saw survive, on a resolution's effect half or a combat
    damage step that is no fork; None otherwise."""
    from effects.domain.effect_targets import derive_targets

    if not _effect_half_or_combat(record):
        return None
    targets = None
    for anthem in anthems(record, lines):
        if not _kept_alive(record, anthem):
            continue
        targets = targets if targets is not None else derive_targets(record)
        if not _already_died(targets, anthem):
            return record, anthem
    return None


class AnthemItem(NamedTuple):
    """One creature on the board as collected or with the anthem destroyed,
    whether the anthem reached it, and whether the rule says it dies there."""

    edit: Edit
    record: object
    creature: str
    dies: bool
    reached: bool = True


def _battlefield_creature(entity) -> bool:
    """A creature on the battlefield with a power and toughness."""
    return entity.on_battlefield and entity.is_creature and entity.pt is not None


def _unreached(entity, anthem: Anthem) -> bool:
    """A battlefield creature the anthem did not reach, its own permanent left out."""
    return (_battlefield_creature(entity) and entity.id != anthem.entity
            and entity.id not in anthem.affected)


def _other_creatures(record, anthem: Anthem) -> list[str]:
    """The battlefield's creatures the anthem did not reach, its own permanent left out."""
    return [entity.id for entity in record.state.entities if _unreached(entity, anthem)]


def items(record, anthem: Anthem) -> list[AnthemItem]:
    """Every creature the anthem reached and every one it did not, as collected
    and with the anthem destroyed."""
    edited = destroyed(record, anthem)
    others = _other_creatures(record, anthem)
    return [*(AnthemItem(Edit.AS_COLLECTED, record, e, False) for e in anthem.affected),
            *(AnthemItem(Edit.ANTHEM_DESTROYED, edited, e, dies_without(record, anthem, e))
              for e in anthem.affected),
            *(AnthemItem(Edit.AS_COLLECTED, record, e, False, reached=False) for e in others),
            *(AnthemItem(Edit.ANTHEM_DESTROYED, edited, e, False, reached=False)
              for e in others)]


# ── reading the model and scoring ───────────────────────────────────────


def predict_items(probe_model, rows: list[AnthemItem], *, chunk: int = 32) -> list[float]:
    """Each creature's predicted death, ``chunk`` records a forward pass."""
    return common.predict_each(probe_model, [row.record for row in rows],
                               lambda i: readout.at_card("dies", rows[i].creature), chunk=chunk)


def _as_collected(row: AnthemItem) -> bool:
    return row.edit == Edit.AS_COLLECTED


def _destroyed_dies(row: AnthemItem) -> bool:
    return row.edit == Edit.ANTHEM_DESTROYED and row.dies


def _destroyed_survives(row: AnthemItem) -> bool:
    return row.edit == Edit.ANTHEM_DESTROYED and not row.dies


def _unreached_as_collected(row: AnthemItem) -> bool:
    return not row.reached and row.edit == Edit.AS_COLLECTED


def _unreached_destroyed(row: AnthemItem) -> bool:
    return not row.reached and row.edit == Edit.ANTHEM_DESTROYED


def _count(pairs, keep) -> int:
    """How many of ``pairs``' rows ``keep`` holds for."""
    return sum(1 for row, _ in pairs if keep(row))


def _mean(pairs, keep) -> float | None:
    """The mean prediction over ``pairs``' rows ``keep`` holds for; None when none does."""
    import numpy as np

    values = [p for row, p in pairs if keep(row)]
    return float(np.mean(values)) if values else None


def _rule_auc(reached) -> float:
    """The AUC of the predictions against the rule's deaths; NaN with no items."""
    if not reached:
        return float("nan")
    return float(common.auc([row.dies for row, _ in reached], [p for _, p in reached]))


def score(rows, predictions) -> dict:
    """The AUC over the reached creatures' items against the rule, the mean
    predicted death of a reached creature as collected and after the edit,
    where the rule kills and where it spares, and an unreached creature's
    before and after the edit."""
    pairs = list(zip(rows, predictions))
    reached = [(row, p) for row, p in pairs if row.reached]
    return {
        "creatures": _count(reached, _as_collected),
        "auc": _rule_auc(reached),
        "as_collected": _mean(reached, _as_collected),
        "destroyed_dies": _mean(reached, _destroyed_dies),
        "destroyed_survives": _mean(reached, _destroyed_survives),
        "rule_dies": _count(reached, _destroyed_dies),
        "unreached": _count(pairs, _unreached_as_collected),
        "unreached_as_collected": _mean(pairs, _unreached_as_collected),
        "unreached_destroyed": _mean(pairs, _unreached_destroyed),
    }


def report(results: dict[str, dict], records: int) -> None:
    """One row per relation variant."""
    from _lib.markdown import print_table

    first = next(iter(results.values()))
    print(f"\nthe anthem destroyed: {records} records, {first['creatures']} creatures it "
          f"reached, {first['rule_dies']} of which the rule kills, {first['unreached']} "
          "creatures it did not reach")
    print_table(["relations", "AUC against the rule", "reached: death as collected",
                 "destroyed, rule kills", "destroyed, rule spares",
                 "unreached: as collected", "unreached: destroyed"],
                [[variant, *(common.fmt(result[key]) for key in (
                    "auc", "as_collected", "destroyed_dies", "destroyed_survives",
                    "unreached_as_collected", "unreached_destroyed"))]
                 for variant, result in results.items()], "lrrrrrr")


# ── the anthem leaving in the record itself ─────────────────────────────


def _left(targets, entity_id: str) -> bool:
    """Whether the record moves ``entity_id`` off the battlefield or out of play."""
    from effects.domain.output_layout import ZONE_OUTCOMES, HeadField, ZoneOutcome

    entry = targets.get(entity_id)
    zone = None if entry is None else entry.fields.get(HeadField.ZONE_OUTCOME)
    return zone is not None and ZONE_OUTCOMES[int(zone)] != ZoneOutcome.STAYED


def leaving(record, lines):
    """``(record, anthem, targets)`` for the first anthem the record itself
    moves off the battlefield, on a resolution's effect half or a combat
    damage step that is no fork; None otherwise."""
    from effects.domain.effect_targets import derive_targets

    if not _effect_half_or_combat(record):
        return None
    found = anthems(record, lines)
    if not found:
        return None
    targets = derive_targets(record)
    return next(((record, anthem, targets) for anthem in found
                 if _left(targets, anthem.entity)), None)


class LeavingItem(NamedTuple):
    """One creature that stays on the battlefield while the anthem leaves:
    whether the anthem reached it, and its recorded power and toughness change."""

    record: object
    creature: str
    reached: bool
    power_delta: float
    toughness_delta: float


def _stays(entity, anthem: Anthem, targets) -> bool:
    """A battlefield creature, not the anthem's own permanent, that the record does not move."""
    return (_battlefield_creature(entity) and entity.id != anthem.entity
            and not _left(targets, entity.id))


def leaving_items(record, anthem: Anthem, targets) -> list[LeavingItem]:
    """Every creature on the battlefield that the record does not move, the
    anthem's own permanent left out."""
    from effects.domain.output_layout import HeadField

    out = []
    for entity in record.state.entities:
        if not _stays(entity, anthem, targets):
            continue
        fields = targets[entity.id].fields if entity.id in targets else {}
        out.append(LeavingItem(record, entity.id, entity.id in anthem.affected,
                               float(fields.get(HeadField.POWER_DELTA, 0.0)),
                               float(fields.get(HeadField.TOUGHNESS_DELTA, 0.0))))
    return out


def _pt_change_at(entity_id: str):
    """A ``common.predict`` read: the expected power and toughness change at
    one card, unconditional (P(affected) times the field's reading)."""
    from effects.domain.head_decoding import HeadReading
    from effects.domain.output_layout import HeadField
    from effects.domain.probe_readouts import card_slots

    def read_one(outputs, verdict, surface, row) -> tuple[float, float]:
        slot = card_slots(surface).get(entity_id)
        if slot is None:
            return float("nan"), float("nan")
        reading = HeadReading(outputs[row, slot])
        return (float(reading.expected(HeadField.POWER_DELTA)),
                float(reading.expected(HeadField.TOUGHNESS_DELTA)))

    return read_one


def predict_leaving(probe_model, rows: list[LeavingItem], *, chunk: int = 32) -> list:
    """Each creature's expected ``(power change, toughness change)``."""
    return common.predict_each(probe_model, [row.record for row in rows],
                               lambda i: _pt_change_at(rows[i].creature), chunk=chunk)


def score_leaving(rows: list[LeavingItem], predictions) -> dict:
    """The recorded and predicted mean toughness change of the reached and the
    unreached creatures, the mean absolute error of the predicted toughness
    change, and the AUC ranking the creatures whose toughness fell by their
    predicted fall."""
    import numpy as np

    toughness = np.array([p[1] for p in predictions], dtype=float)
    recorded = np.array([row.toughness_delta for row in rows], dtype=float)
    reached = np.array([row.reached for row in rows], dtype=bool)
    fell = recorded < 0

    def mean(values, keep) -> float | None:
        return float(np.nanmean(values[keep])) if keep.any() else None

    return {
        "records": len({id(row.record) for row in rows}),
        "reached": int(reached.sum()), "unreached": int((~reached).sum()),
        "fell": int(fell.sum()),
        "reached_recorded": mean(recorded, reached),
        "reached_predicted": mean(toughness, reached),
        "unreached_recorded": mean(recorded, ~reached),
        "unreached_predicted": mean(toughness, ~reached),
        "mae": mean(np.abs(toughness - recorded), np.ones_like(fell)),
        "auc": (float(common.auc(list(fell), list(-toughness)))
                if fell.any() and (~fell).any() else float("nan")),
    }


def report_leaving(results: dict[str, dict]) -> None:
    from _lib.markdown import print_table

    first = next(iter(results.values()))
    print(f"\nthe anthem leaves in the record: {first['records']} records, "
          f"{first['reached']} creatures it reached ({first['fell']} creatures in all lose "
          f"toughness), {first['unreached']} it did not; recorded mean toughness change: "
          f"reached {common.fmt(first['reached_recorded'])}, unreached "
          f"{common.fmt(first['unreached_recorded'])}")
    print_table(["relations", "reached: predicted toughness change",
                 "unreached: predicted toughness change", "mean absolute error",
                 "AUC, toughness fell"],
                [[variant, *(common.fmt(result[key]) for key in (
                    "reached_predicted", "unreached_predicted", "mae", "auc"))]
                 for variant, result in results.items()], "lrrrr")


# ── the relation variants ───────────────────────────────────────────────


#: Each variant's name and the relation families it removes (None: every type).
VARIANTS: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    (relation_ablation.AS_TRAINED, ()),
    (relation_ablation.NO_RELATIONS, None),
    ("affects removed", ("affects",)),
    ("attached to removed", ("attached_to",)),
)


def under_variants(probe_model, measure) -> dict[str, object]:
    """``measure()`` once per relation variant, the tables restored after each."""
    from effects.domain.relation_types import FAMILIES

    out = {}
    for name, families in VARIANTS:
        rows = relation_ablation.family_types(FAMILIES if families is None else families)
        with relation_ablation.zeroed(probe_model.predictor,
                                      [r for types in rows.values() for r in types]):
            out[name] = measure()
    return out


def _options(parser) -> None:
    parser.add_argument("--leaving-records", type=int, default=2000,
                        help="records where the anthem leaves, read at most")
    parser.add_argument("--output", type=Path, default=None,
                        help="the report directory, where run.json is kept (the tables "
                             "go to the console; tee it into console.log there)")


def main() -> None:
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    args, context = common.grid_run(__doc__, records=400, per_game=3, options=_options)
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
    raise SystemExit(run_script(args.output, lambda: _run(args, context), ScriptRun(
        script=__file__, inputs=[args.checkpoint, context.corpus, *context.cards_folders])))


def _run(args, context) -> int:
    sidecars = context.sidecars()
    shards = context.validation_shards(args.shards)
    found = record_walk.qualifying(shards, lambda record: chosen(record, sidecars),
                                   args.records, per_game=args.per_game)
    rows = [row for record, anthem in found for row in items(record, anthem)]
    left = record_walk.qualifying(shards, lambda record: leaving(record, sidecars),
                                  args.leaving_records, per_game=args.per_game)
    leaving_rows = [row for record, anthem, targets in left
                    for row in leaving_items(record, anthem, targets)]
    probe_model = context.model([row.record for row in rows]
                                + [row.record for row in leaving_rows])
    common.heading(args, context, f"{len(found)} validation boards with an anthem keeping "
                   f"a damaged creature alive, {len(left)} where an anthem leaves")
    report(under_variants(probe_model, lambda: score(rows, predict_items(probe_model, rows))),
           len(found))
    report_leaving(under_variants(probe_model, lambda: score_leaving(
        leaving_rows, predict_leaving(probe_model, leaving_rows))))
    return 0


if __name__ == "__main__":
    main()
