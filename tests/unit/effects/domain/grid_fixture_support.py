"""Grid boards built from the gen-3 fixture records: a cleared one-on-one block, a
qualifying evasion pair, and ``derive_targets`` patched to the rule's outcomes."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from effects.domain.board_edits import BoardEdit
from effects.domain.grid_edits import side_of
from effects.domain.rule_outcomes import step_deaths

#: The rule's deaths over a power x toughness grid: lethal where power reaches toughness.
LETHAL_STEP = np.array([[float(p >= t) for t in range(1, 9)] for p in range(1, 9)])


def _cleared_entity(entity, attacker, blocker):
    """``entity`` with the pair's damage and keywords cleared and their block set."""
    if entity.id in (attacker, blocker):
        entity = replace(entity, damage=0, granted_temporary=replace(
            entity.granted_temporary, keywords=()))
    if entity.id == attacker:
        entity = replace(entity, combat=replace(entity.combat, blocked_by=(blocker,)))
    if entity.id == blocker:
        entity = replace(entity, combat=replace(entity.combat, blocking=(attacker,)))
    return entity


def one_on_one(records):
    """A fixture combat turned into one attacker blocked by one blocker, both
    cleared of damage and keywords."""
    from effects.domain.records import RecordKind

    record = next(r for r in records if r.kind is RecordKind.COMBAT
                  and sum(1 for b in r.payload.blocks.values() if b) == 1)
    attacker, (blocker, *_) = next((a, b) for a, b in record.payload.blocks.items() if b)
    entities = [_cleared_entity(e, attacker, blocker) for e in record.state.entities]
    record = replace(
        record, fork=False, interventional=False, mirror_of=None,
        payload=replace(record.payload, blocks={attacker: (blocker,)}, probed_keyword=None),
        state=replace(record.state, entities=tuple(entities),
                      global_=replace(record.state.global_, combat_substep="regular")))
    return record, attacker, blocker


def keyword_set(entity):
    return set(entity.granted_temporary.keywords)


def deaths_by_the_rule(record, attacker: str, blocker: str) -> dict:
    """The ``derive_targets`` outcomes the damage-step rule gives one block."""
    from effects.domain.effect_head_layout import ZONE_OUTCOMES

    a, _ = side_of(record, attacker)
    b, _ = side_of(record, blocker)
    died = ZONE_OUTCOMES.index("died")
    return {e: SimpleNamespace(fields={"zone_outcome": died} if dies else {}, unknown=set())
            for e, dies in zip((attacker, blocker), step_deaths(a, b))}


def report_outcomes(monkeypatch, outcome: dict) -> None:
    """``derive_targets`` patched to return ``outcome`` for every record: in
    ``effect_targets`` and in ``grid_edits``, which binds the name at import."""
    import effects.domain.effect_targets as effect_targets
    import effects.domain.grid_edits as grid_edits

    for module in (effect_targets, grid_edits):
        monkeypatch.setattr(module, "derive_targets", lambda r: outcome)


def outcome_by_the_rule(monkeypatch, record, attacker: str, blocker: str) -> dict:
    """``derive_targets`` patched to report the deaths the damage-step rule gives the
    block; returned so a test can change one creature's outcome."""
    outcome = deaths_by_the_rule(record, attacker, blocker)
    report_outcomes(monkeypatch, outcome)
    return outcome


def block_pair(records):
    """A fixture block-legality record made to qualify: a red attacker, a green blocker."""
    from effects.domain.records import PlayabilityBlockersPayload

    record = next(r for r in records if isinstance(r.payload, PlayabilityBlockersPayload)
                  and r.payload.legal_blockers)
    attacker, blocker = record.payload.anchor_attacker, record.payload.legal_blockers[0]
    board = (BoardEdit(record).set_colours(attacker, ("R",)).set_colours(blocker, ("G",))
             .edit_entity(blocker, lambda e: replace(e, types=("creature",))))
    for entity in (attacker, blocker):
        board = board.edit_entity(entity, lambda e: replace(
            e, granted_temporary=replace(e.granted_temporary, keywords=())))
    return board.record, attacker, blocker


def gen3_block_pair(records):
    """A fixture blockers record made to qualify: a red goblin attacker, a green
    elf blocker of mana value 2, neither with keywords."""
    from effects.domain.records import PlayabilityBlockersPayload

    record = next(r for r in records if isinstance(r.payload, PlayabilityBlockersPayload)
                  and r.payload.legal_blockers)
    attacker, blocker = record.payload.anchor_attacker, record.payload.legal_blockers[0]

    def bare(entity, colours, subtypes):
        return replace(entity, colors=colours, types=("creature",), subtypes=subtypes,
                       mana_value=2, lines=(), granted_temporary=replace(
                           entity.granted_temporary, keywords=()))

    board = (BoardEdit(record)
             .edit_entity(attacker, lambda e: bare(e, ("R",), ("goblin",)))
             .edit_entity(blocker, lambda e: bare(e, ("G",), ("elf",))))
    return board.record, attacker, blocker


def differences(before, after) -> set[str]:
    """Which top-level parts of a record's state differ."""
    changed = set()
    if before.state.players != after.state.players:
        changed.add("players")
    if before.state.entities != after.state.entities:
        changed.add("entities")
    if before.payload != after.payload or before.ability != after.ability:
        changed.add("record")
    return changed
