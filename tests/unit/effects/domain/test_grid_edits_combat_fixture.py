"""The combat grids (``grid_edits``) on gen-3 fixture combats: which blocks
qualify, one blocked attacker or several, and the boards and rule each grid edits."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from effects.domain.board_edits import BoardEdit
from effects.domain.grid_edits import VARIANTS, grid_block, grid_records, grid_sources
from tests.unit.effects.builders import curated_fixture_records
from tests.unit.effects.domain.grid_fixture_support import (
    LETHAL_STEP,
    deaths_by_the_rule,
    differences,
    keyword_set,
    one_on_one,
    outcome_by_the_rule,
    report_outcomes,
)


@pytest.fixture(scope="module")
def records():
    return curated_fixture_records()


def _forks_or_double_blocks(record) -> bool:
    return bool(record.fork) or any(len(b) > 1 for b in record.payload.blocks.values())


class TestCombatGrid:
    def test_power_edits_one_entity_only(self, records):
        record, attacker, _ = one_on_one(records)
        edited = BoardEdit(record).set_power(attacker, 7).record
        assert edited.state.entity(attacker).pt.total[0] == 7
        assert (edited.state.entity(attacker).pt.total[1]
                == record.state.entity(attacker).pt.total[1])
        assert differences(record, edited) == {"entities"}

    def test_a_granted_keyword_is_added_once(self, records):
        record, attacker, _ = one_on_one(records)
        once = BoardEdit(record).grant_keyword(attacker, "deathtouch")
        twice = once.grant_keyword(attacker, "deathtouch").record
        assert twice.state.entity(attacker).granted_temporary.keywords.count("deathtouch") == 1

    def test_a_one_on_one_block_qualifies_when_its_outcome_obeys_the_rule(
        self, records, monkeypatch,
    ):
        from effects.domain.effect_head_layout import ZONE_OUTCOMES

        record, attacker, blocker = one_on_one(records)
        outcome = outcome_by_the_rule(monkeypatch, record, attacker, blocker)
        assert grid_block(record, keyword_set, "one") == (attacker, blocker)
        dies = bool(outcome[blocker].fields)
        outcome[blocker] = SimpleNamespace(
            fields={} if dies else {"zone_outcome": ZONE_OUTCOMES.index("died")}, unknown=set())
        assert grid_block(record, keyword_set, "one") is None

    def test_a_probe_fork_or_two_blockers_never_qualify(self, records):
        from effects.domain.records import RecordKind

        for record in records:
            if record.kind is RecordKind.COMBAT and _forks_or_double_blocks(record):
                assert grid_block(record, keyword_set, "one") is None

    def test_grid_rules_follow_the_keyword(self, records):
        record, attacker, blocker = one_on_one(records)
        rows, rule = grid_records(record, (attacker, blocker), "blocker", "none")
        assert len(rows) == 8 and all(len(row) == 8 for row in rows)
        assert np.array_equal(rule, LETHAL_STEP)
        assert rows[2][5].state.entity(attacker).pt.total[0] == 3
        assert rows[2][5].state.entity(blocker).pt.total[1] == 6
        _, rule = grid_records(record, (attacker, blocker), "blocker", "attacker-deathtouch")
        assert rule.min() == 1.0
        _, rule = grid_records(record, (attacker, blocker), "blocker", "blocker-indestructible")
        assert rule.max() == 0.0

    def test_a_first_striker_is_read_in_the_first_strike_step(self, records):
        record, attacker, blocker = one_on_one(records)
        pair = (attacker, blocker)
        rows, rule = grid_records(record, pair, "blocker", "attacker-first-strike")
        assert rows[0][0].state.global_.combat_substep == "first_strike"
        assert np.array_equal(rule, LETHAL_STEP)
        _, rule = grid_records(record, pair, "attacker", "attacker-first-strike")
        assert rule.max() == 0.0
        _, rule = grid_records(record, pair, "blocker", "blocker-first-strike")
        assert rule.max() == 0.0
        _, rule = grid_records(record, pair, "attacker", "blocker-first-strike")
        assert np.array_equal(rule, LETHAL_STEP)

    def test_a_double_strikers_second_hit_lands_on_the_first(self, records):
        record, attacker, blocker = one_on_one(records)
        rows, rule = grid_records(
            record, (attacker, blocker), "blocker", "attacker-double-strike-second-hit")
        assert rows[2][5].state.global_.combat_substep == "regular"
        assert rows[2][5].state.entity(blocker).damage == 3
        assert np.array_equal(rule, np.array([[float(2 * p >= t) for t in range(1, 9)]
                                              for p in range(1, 9)]))

    def test_a_first_strike_step_record_never_qualifies(self, records, monkeypatch):
        record, attacker, blocker = one_on_one(records)
        outcome_by_the_rule(monkeypatch, record, attacker, blocker)
        assert grid_block(record, keyword_set, "one") == (attacker, blocker)
        first = BoardEdit(record).set_step("first_strike").record
        assert grid_block(first, keyword_set, "one") is None

    def test_damage_the_step_already_marked_is_cleared_and_other_damage_disqualifies(
        self, records, monkeypatch,
    ):
        record, attacker, blocker = one_on_one(records)
        power = record.state.entity(attacker).pt.total[0]
        marked = BoardEdit(record).set_marked_damage(blocker, power).record
        outcome_by_the_rule(monkeypatch, record, attacker, blocker)
        assert grid_block(marked, keyword_set, "one") == (attacker, blocker)
        earlier = BoardEdit(record).set_marked_damage(blocker, power + 1).record
        assert grid_block(earlier, keyword_set, "one") is None
        rows, rule = grid_records(marked, (attacker, blocker), "attacker", "none")
        assert all(cell.state.entity(blocker).damage == 0 for row in rows for cell in row)
        assert np.array_equal(rule, LETHAL_STEP)

    def test_a_combat_grid_qualifies_a_block_with_the_rules_outcomes(
        self, records, monkeypatch,
    ):
        record, attacker, blocker = one_on_one(records)
        outcome_by_the_rule(monkeypatch, record, attacker, blocker)
        grids = {g.name: g for g in grid_sources(None, keyword_set)}
        found = grids["combat/none/blocker"].qualify(record)
        assert found.entities == (attacker, blocker)
        assert found.outcomes == tuple(LETHAL_STEP.ravel())
        assert len(grids["combat/none/blocker"].cells) == 64
        assert set(grids["combat/attacker-deathtouch/blocker"].qualify(record).outcomes) == {1.0}


# ── combats with several blocked attackers ──────────────────────────────


def _copy_of_pair_member(entity, attacker, blocker, copy_ids):
    """A copy of the attacker or the blocker under its new id and the new pair's block."""
    a2, b2 = copy_ids
    if entity.id == attacker:
        return replace(entity, id=a2, combat=replace(entity.combat, blocked_by=(b2,)))
    if entity.id == blocker:
        return replace(entity, id=b2, combat=replace(entity.combat, blocking=(a2,)))
    return None


def _two_pairs(records, monkeypatch):
    """A fixture one-on-one block with a second pair beside it (copies of the
    first, under new ids), every outcome the rule's."""
    record, attacker, blocker = one_on_one(records)
    copy_ids = (f"{attacker}~2", f"{blocker}~2")
    copies = [c for e in record.state.entities
              if (c := _copy_of_pair_member(e, attacker, blocker, copy_ids))]
    record = replace(
        record,
        payload=replace(record.payload, blocks={attacker: (blocker,), copy_ids[0]: (copy_ids[1],)}),
        state=replace(record.state, entities=(*record.state.entities, *copies)))
    outcome = {**deaths_by_the_rule(record, attacker, blocker),
               **deaths_by_the_rule(record, *copy_ids)}
    report_outcomes(monkeypatch, outcome)
    return record, (attacker, blocker), copy_ids


class TestSeveralBlocks:
    def test_several_blocked_attackers_qualify_for_their_own_grid_only(
        self, records, monkeypatch,
    ):
        record, first, second = _two_pairs(records, monkeypatch)
        assert grid_block(record, keyword_set, "one") is None
        assert grid_block(record, keyword_set, "several") == min(first, second)

    def test_a_pair_that_breaks_the_rule_disqualifies_the_combat(self, records, monkeypatch):
        import effects.domain.effect_targets as effect_targets

        record, first, second = _two_pairs(records, monkeypatch)
        outcome = dict(effect_targets.derive_targets(record))
        flipped = "zone_outcome" not in outcome[second[1]].fields
        outcome[second[1]] = SimpleNamespace(
            fields={"zone_outcome": 1} if flipped else {}, unknown=set())
        report_outcomes(monkeypatch, outcome)
        assert grid_block(record, keyword_set, "several") is None

    def test_the_grid_edits_one_pair_and_scores_it_by_the_rule(self, records, monkeypatch):
        record, first, second = _two_pairs(records, monkeypatch)
        attacker, blocker = grid_block(record, keyword_set, "several")
        other = second if (attacker, blocker) == first else first
        rows, rule = grid_records(record, (attacker, blocker), "blocker", "none")
        assert np.array_equal(rule, LETHAL_STEP)
        cell = rows[2][4]
        assert cell.state.entity(attacker).power == 3
        assert cell.state.entity(blocker).toughness == 5
        for entity in other:
            assert cell.state.entity(entity) == record.state.entity(entity)

    def test_the_freeze_freezes_the_several_block_grids_beside_the_rest(self):
        names = [grid.name for grid in grid_sources(None, keyword_set)]
        several = [n for n in names if n.startswith("combat-several/")]
        assert len(several) == 2 * len(VARIANTS)
        assert len([n for n in names if n.startswith("combat/")]) == len(several)
        assert names[0] == "damage" and names[-1] == "evasion"
        assert len(set(names)) == len(names)

    def test_a_several_block_grid_qualifies_with_the_rule_s_outcomes(
        self, records, monkeypatch,
    ):
        record, first, second = _two_pairs(records, monkeypatch)
        grids = {g.name: g for g in grid_sources(None, keyword_set)}
        found = grids["combat-several/none/blocker"].qualify(record)
        assert found.entities == min(first, second)
        assert len(found.outcomes) == 64
