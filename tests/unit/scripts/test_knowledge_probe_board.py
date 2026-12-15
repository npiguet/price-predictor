"""The knowledge probes' board abilities, and rung 3's reading of the head."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from effect_knowledge_probes import board, board_table, readout

# ── board abilities ─────────────────────────────────────────────────────


def _key(trait_kind: str, face: int = 0):
    from effects.domain.provenance import ProvenanceKey

    return ProvenanceKey("cardsfolder/x/x.txt", face, trait_kind, 0)


class _Sidecars:
    """A sidecar cache over made-up lines: ``get`` for a card, ``line_or_none`` for a key."""

    def __init__(self, lines, api_by_kind=None):
        self.lines = lines
        self.api_by_kind = api_by_kind or {}

    def get(self, script_file):
        return SimpleNamespace(lines=self.lines)

    def line_or_none(self, key):
        api = self.api_by_kind.get(key.trait_kind)
        return None if api is None else _line_of(api)


def _line_of(api, *keys):
    from effects.domain.provenance import SidecarLine

    # A keyword line's script is its keyword; any other line's, a script.
    text = "Flying" if api == "Keyword" else f"AB$ {api}"
    return SidecarLine(
        line_index=0, line_kind="static", provenance=keys,
        script_api_type=api, script_text=text, prose_offset=0,
    )


def _legality(*forbidden_kinds):
    from effects.domain.records import PlayabilitySubkind, RecordKind

    return SimpleNamespace(
        kind=RecordKind.PLAYABILITY, subkind=PlayabilitySubkind.BLOCKERS,
        payload=SimpleNamespace(forbidden=[
            SimpleNamespace(responsible_static=(_key(kind),)) for kind in forbidden_kinds]),
    )


class TestBoard:
    def test_legality_is_split_by_the_restricting_static(self):
        sidecars = _Sidecars([], {"static": "CantBlock", "keyword": "Keyword"})
        assert board.subset_of(_legality("static", "keyword"), sidecars) == "legality-static"
        assert board.subset_of(_legality("keyword"), sidecars) == "legality-keyword"
        assert board.subset_of(_legality(), sidecars) == "legality-none"
        assert board.subset_of(_legality("trigger"), sidecars) is None

    def test_collect_stops_each_subset_at_its_quota(self):
        sidecars = _Sidecars([], {"static": "CantBlock"})
        chosen = board.collect([_legality()] * 5 + [_legality("static")] * 2,
                               sidecars, per_subset=3)
        assert len(chosen["legality-none"]) == 3
        assert len(chosen["legality-static"]) == 2
        assert set(chosen) == set(board.SUBSETS)

    def test_fixture_records_land_in_subsets_that_fit_them(self, records, sidecars):
        from effects.domain.records import Moment, RecordKind

        seen = set()
        for record in records:
            name = board.subset_of(record, sidecars)
            if name is None:
                continue
            seen.add(name)
            if name.startswith("legality"):
                assert record.kind is RecordKind.PLAYABILITY
            else:
                assert record.kind is RecordKind.RESOLUTION
                assert record.moment is Moment.RESOLUTION
            if name == "resolution-replacement":
                assert any(
                    "replacement" in board.unlisted_kinds(entity)
                    for entity in record.state.entities
                    if entity.zone == "battlefield" and entity.id != record.state.refs.source)
        assert {"legality-none", "resolution-none", "resolution-replacement"} <= seen

    def test_the_table_sets_subsets_side_by_side(self):
        body = {"base_loss": 0.5, "noise": {"cards": 0.01, "act": 0.2, "all": 0.2}}
        result = {
            "legality-static": {"n": {"card-disjoint": 3}, "ablation": {"blocker_legal": body}},
            "legality-none": {"n": {"card-disjoint": 4}, "ablation": {"blocker_legal": body}},
        }
        text = board_table.render(result)
        assert "| field | legality-static | legality-none |" in text
        assert "| blocker_legal | 0.500 | 0.500 |" in text
        assert "| blocker_legal | 0.010 | 0.010 |" in text
        assert "legality-static 3" in text

    def test_a_field_no_subset_measured_is_left_out(self):
        zero = {"base_loss": 0.0, "noise": {"cards": 0.0}}
        result = {"legality-none": {"n": {"card-disjoint": 1},
                                    "ablation": {"colors_lost": zero}}}
        assert "colors_lost" not in board_table.render(result)


class TestRung3ReadsTheRightOutput:
    """Rung 3 is the model's own prediction, read from the output that learned it."""

    def _outputs(self, affected_logit: float, legal_logit: float):
        import torch

        from effects.domain.output_layout import AFFECTED_INDEX, FIELD_SLICES, PER_ENTITY_WIDTH

        vector = torch.zeros(1, 1, PER_ENTITY_WIDTH)
        vector[0, 0, AFFECTED_INDEX] = affected_logit
        vector[0, 0, FIELD_SLICES["target_legal"][0]] = legal_logit
        return vector

    @pytest.mark.parametrize("target", ["legal_target", "legal_target_protected"])
    def test_target_legality_reads_the_field_not_p_affected(self, target):
        """Gen-3 trains `target_legal` on every card and player of a targeting
        decision, 1 at a legal target and 0 elsewhere, and no affected output on a
        decision record (FR-074): the field is what learned legality."""
        import torch

        outputs = self._outputs(affected_logit=-3.0, legal_logit=5.0)
        value = readout.read(target, outputs, None, readout.ReadAt(0, 0))
        assert value == pytest.approx(float(torch.sigmoid(torch.tensor(5.0))))

    def test_damage_taken_reads_the_amount_alone(self):
        """Every damage_taken item took damage, so the affected output's doubt about
        whether the creature was hit must not scale the head's amount."""
        import math

        from effects.domain.output_layout import FIELD_SLICES

        outputs = self._outputs(affected_logit=-3.0, legal_logit=0.0)
        outputs[0, 0, FIELD_SLICES["damage_taken"][0]] = math.log(3.0)
        value = readout.read("damage_taken", outputs, None, readout.ReadAt(0, 0))
        assert value == pytest.approx(3.0)
