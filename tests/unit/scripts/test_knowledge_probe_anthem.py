"""The gen-3 anthem probe."""

from __future__ import annotations

from types import SimpleNamespace

from effect_knowledge_probes import (
    anthem,
)
from effect_knowledge_probes.vocabulary import Edit

from effects.domain.board_edits import BoardEdit
from effects.domain.records import Moment, RecordKind
from tests.unit.scripts.knowledge_probe_support import probabilities


def _combat_or_resolution(record) -> bool:
    if record.fork:
        return False
    if record.kind is RecordKind.COMBAT:
        return True
    return record.kind is RecordKind.RESOLUTION and record.moment is Moment.RESOLUTION


def _kept_alive_board(record, found, sidecars):
    """``record`` with the first creature ``found`` reaches given the damage the
    anthem alone keeps from being lethal, or None when no such damage exists.
    An anthem reaching its own creature is passed over: destroying it takes
    the creature too."""
    others = [ref for ref in found.affected if ref != found.entity]
    if not others:
        return None
    creature = record.state.entity(others[0])
    damage = creature.toughness - found.boost[1]
    if damage <= 0:
        return None
    edited = BoardEdit(record).set_marked_damage(creature.id, damage).record
    if anthem.chosen(edited, sidecars) is None:
        return None
    return edited, found, creature.id


def _anthem_board(records, sidecars):
    """A fixture board with an anthem, one creature it reaches given damage
    the anthem alone keeps from being lethal."""
    for record in filter(_combat_or_resolution, records):
        for found in anthem.anthems(record, sidecars):
            board = _kept_alive_board(record, found, sidecars)
            if board is not None:
                return board
    raise AssertionError("no fixture board holds an anthem")


class TestAnthem:
    def test_an_anthem_never_reaches_its_own_permanent(self, records, sidecars):
        found = [a for record in filter(_combat_or_resolution, records)
                 for a in anthem.anthems(record, sidecars)]
        assert found and all(a.entity not in a.affected for a in found)

    def test_destroying_the_anthem_kills_what_it_kept_alive(self, records, sidecars):
        record, found, creature = _anthem_board(records, sidecars)
        assert anthem.dies_without(record, found, creature)
        after = anthem.destroyed(record, found)
        assert after.state.entity(found.entity) is None
        before, now = record.state.entity(creature), after.state.entity(creature)
        assert now.toughness == before.toughness - found.boost[1]
        assert now.damage == before.damage
        for link in after.state.links or ():
            assert found.entity not in (getattr(link.from_, "entity", link.from_),
                                        getattr(link.to, "entity", link.to))
        assert not any(line.granted and found.key in line.keys for line in now.lines or ())

    def test_each_creature_is_read_as_collected_and_destroyed(
        self, records, sidecars, probe_model,
    ):
        record, found, creature = _anthem_board(records, sidecars)
        rows = anthem.items(*anthem.chosen(record, sidecars))
        assert {row.edit for row in rows} == {Edit.AS_COLLECTED, Edit.ANTHEM_DESTROYED}
        assert all(not row.dies for row in rows if row.edit == Edit.AS_COLLECTED)
        assert any(row.dies for row in rows
                   if row.edit == Edit.ANTHEM_DESTROYED and row.creature == creature)
        predictions = anthem.predict_items(probe_model, rows)
        probabilities(predictions)
        result = anthem.score(rows, predictions)
        assert result["rule_dies"] >= 1 and result["creatures"] == len(found.affected)
        anthem.report({"as trained": result}, 1)

    def test_the_creatures_the_anthem_did_not_reach_are_read_outside_the_auc(
        self, records, sidecars, probe_model,
    ):
        record, found, _creature = _anthem_board(records, sidecars)
        rows = anthem.items(*anthem.chosen(record, sidecars))
        unreached = [row for row in rows if not row.reached]
        assert unreached and not any(row.dies for row in unreached)
        assert not {row.creature for row in unreached} & {*found.affected, found.entity}
        predictions = anthem.predict_items(probe_model, rows)
        reached_only = [(row, p) for row, p in zip(rows, predictions) if row.reached]
        assert anthem.score(rows, predictions)["auc"] == anthem.score(
            [row for row, _ in reached_only], [p for _, p in reached_only])["auc"]
        assert anthem.score(rows, predictions)["unreached"] == len(unreached) // 2

    def test_an_anthem_leaving_in_the_record_is_read_by_each_creature_s_recorded_change(
        self, records, sidecars, probe_model, monkeypatch,
    ):
        import torch

        import effects.domain.effect_targets as effect_targets
        from effects.domain.output_layout import ZONE_OUTCOMES
        from effects.domain.relation_attention import RelationEncoderLayer

        record, found, creature = _anthem_board(records, sidecars)
        died = SimpleNamespace(fields={"zone_outcome": ZONE_OUTCOMES.index("died")})
        lost = SimpleNamespace(fields={"toughness_delta": -float(found.boost[1]),
                                       "power_delta": -float(found.boost[0])})
        monkeypatch.setattr(effect_targets, "derive_targets",
                            lambda r: {found.entity: died, creature: lost})
        chosen = anthem.leaving(record, sidecars)
        assert chosen is not None and chosen[1].entity == found.entity
        rows = anthem.leaving_items(*chosen)
        assert found.entity not in {row.creature for row in rows}
        assert [row.toughness_delta for row in rows if row.creature == creature] == [
            -float(found.boost[1])]
        assert all(row.toughness_delta == 0 for row in rows if row.creature != creature)
        layers = [m for m in probe_model.predictor.modules() if isinstance(m, RelationEncoderLayer)]
        before = [layer.rel_k.detach().clone() for layer in layers]
        results = anthem.under_variants(probe_model, lambda: anthem.score_leaving(
            rows, anthem.predict_leaving(probe_model, rows)))
        assert list(results) == [name for name, _ in anthem.VARIANTS]
        assert all(torch.equal(layer.rel_k, keys) for layer, keys in zip(layers, before))
        assert results["as trained"]["reached"] == sum(row.reached for row in rows)
        assert results["as trained"]["fell"] == 1
        anthem.report_leaving(results)

    def test_a_creature_that_died_disqualifies_the_board(self, records, sidecars, monkeypatch):
        import effects.domain.effect_targets as effect_targets
        from effects.domain.output_layout import ZONE_OUTCOMES

        record, found, creature = _anthem_board(records, sidecars)
        died = SimpleNamespace(fields={"zone_outcome": ZONE_OUTCOMES.index("died")}, unknown=set())
        monkeypatch.setattr(effect_targets, "derive_targets", lambda r: {creature: died})
        assert anthem.chosen(record, sidecars) is None
