"""The evasion grid (``grid_edits``) on gen-3 fixture block-legality records:
which pairs qualify, each cell's keyword and trait, and the protection rows over
every quality."""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import pytest

from effects.domain.board_edits import BoardEdit
from effects.domain.grid_edits import (
    ATTACKER_KEYWORDS,
    BLOCKER_TRAITS,
    PROTECTION_ROWS,
    EvasionGrid,
    evasion_cell,
    evasion_pair,
)
from tests.unit.effects.builders import GEN3_SIDECAR_FOLDERS, curated_fixture_records
from tests.unit.effects.domain.grid_fixture_support import (
    block_pair,
    gen3_block_pair,
    keyword_set,
)


@pytest.fixture(scope="module")
def records():
    return curated_fixture_records()


@pytest.fixture(scope="module")
def keywords_of():
    from effects.domain.damage_step_keywords import KeywordResolver
    from effects.infrastructure.converted_trees import SourceTrees

    return KeywordResolver(SourceTrees.of(GEN3_SIDECAR_FOLDERS, None).sidecar_cache()).keywords_of


class TestEvasionGrid:
    def test_a_cell_grants_the_keyword_and_the_trait_and_scores_them(self, records):
        record, attacker, blocker = block_pair(records)
        cell, rule = evasion_cell(record, (attacker, blocker), "flying", None)
        assert "flying" in cell.state.entity(attacker).granted_temporary.keywords
        assert rule is False
        cell, rule = evasion_cell(record, (attacker, blocker), "flying", "reach")
        assert "reach" in cell.state.entity(blocker).granted_temporary.keywords
        assert rule is True
        _, rule = evasion_cell(record, (attacker, blocker), "intimidate", "shares-colour")
        assert rule is True
        _, rule = evasion_cell(record, (attacker, blocker), "fear", "artifact")
        assert rule is True

    def test_protection_resolves_against_the_blockers_colour(self, records):
        record, attacker, blocker = block_pair(records)
        cell, rule = evasion_cell(record, (attacker, blocker), "protection-blocker", None)
        assert "protection_from_green" in cell.state.entity(attacker).granted_temporary.keywords
        assert rule is False
        cell, rule = evasion_cell(record, (attacker, blocker), "protection-other", None)
        granted = cell.state.entity(attacker).granted_temporary.keywords
        assert any(k.startswith("protection_from_") and k != "protection_from_green"
                   and k != "protection_from_red" for k in granted)
        assert rule is True

    def test_qualification(self, records):
        record, attacker, blocker = block_pair(records)
        assert evasion_pair(record, keyword_set) == (attacker, blocker)
        assert evasion_pair(replace(record, fork=True), keyword_set) is None
        flying = BoardEdit(record).grant_keyword(attacker, "flying").record
        assert evasion_pair(flying, keyword_set) is None
        black = BoardEdit(record).set_colours(blocker, ("B",)).record
        assert evasion_pair(black, keyword_set) is None

    def test_the_evasion_grid_qualifies_a_block_with_the_rules_outcomes(self, records):
        record, attacker, blocker = block_pair(records)
        grid = EvasionGrid(keyword_set)
        found = grid.qualify(record)
        assert found.entities == (attacker, blocker)
        assert len(found.outcomes) == len(grid.cells)
        assert found.outcomes[grid.cells.index("flying|none")] == 0.0
        assert found.outcomes[grid.cells.index("flying|reach")] == 1.0
        assert grid.qualify(replace(record, fork=True)) is None


# ── the protection rows over every quality ──────────────────────────────


class _Case(NamedTuple):
    row: str
    fragment: str | None
    column: str | None
    allowed: bool


def _case_id(case: _Case) -> str:
    return "-".join(str(part) for part in case)


_CASES = [
    _Case("protection-blocker", "Protection from green", None, False),
    _Case("protection-other", None, None, True),
    _Case("protection-type-blocker", "Protection:Elf", None, False),
    _Case("protection-type-blocker", "Protection:Elf", "black", False),
    _Case("protection-type-other", "Protection:Kraken", None, True),
    _Case("protection-creatures", "Protection:Creature", "reach", False),
    _Case("protection-artifacts", "Protection:Artifact", None, True),
    _Case("protection-artifacts", "Protection:Artifact", "artifact", False),
    _Case("protection-monocolored", "Protection:Card.MonoColor:monocolored", None, False),
    _Case("protection-multicolored", "Protection:Card.MultiColor:multicolored", None, True),
    _Case("protection-mana-value-3-or-less", "Protection:Card.cmcLE3:mana value 3 or less",
          None, False),
    _Case("protection-everything", "Protection from everything", "flying", False),
]


class TestProtectionRows:
    @pytest.mark.parametrize("case", _CASES, ids=_case_id)
    def test_each_quality_is_granted_as_forge_writes_it_and_ruled(self, records, case):
        record, attacker, blocker = gen3_block_pair(records)
        cell, rule = evasion_cell(record, (attacker, blocker), case.row, case.column)
        lines = cell.state.entity(attacker).lines
        granted = [line.fragment for line in lines if line.granted and line.kind == "keyword"]
        assert len(granted) == 1
        if case.fragment is not None:
            assert granted == [case.fragment]
        assert rule is case.allowed

    def test_every_row_is_a_grid_row_and_a_frozen_cell(self, keywords_of):
        assert set(PROTECTION_ROWS) <= set(ATTACKER_KEYWORDS)
        grid = EvasionGrid(keywords_of)
        assert len(grid.cells) == len(ATTACKER_KEYWORDS) * len(BLOCKER_TRAITS)
        assert "protection-everything|none" in grid.cells

    def test_a_blocker_without_a_creature_type_reads_another_type(self, records):
        record, attacker, blocker = gen3_block_pair(records)
        record = BoardEdit(record).edit_entity(
            blocker, lambda e: replace(e, subtypes=())).record
        _, rule = evasion_cell(record, (attacker, blocker), "protection-type-blocker", None)
        assert rule is True
