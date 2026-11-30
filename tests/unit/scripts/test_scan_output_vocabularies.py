"""``scan_output_vocabularies.py``, ``output_list_survey`` and the module the scan writes
(root spec section 11.2, section 11.3)."""

from __future__ import annotations

import json

import pytest
import scan_output_vocabularies as sov
from _lib.generated_module import FORGE

from effects.domain.effect_head_layout import OVERLAY_KEYWORDS
from effects.domain.event_schema import Event, EventType
from effects.domain.forge_vocabularies import SUBTYPES
from effects.domain.keyword_names import normalize_keyword
from effects.domain.output_list_survey import (
    keywords_named,
    ordered_keywords,
    subtypes_named,
    subtypes_of,
    type_tokens,
)
from effects.domain.output_vocabularies import KEYWORDS_CHANGED, SUBTYPES_CHANGED
from effects.domain.records import ContinuousPayload, Contribution, RecordKind, ResolutionPayload
from tests.unit.effects.builders import FIXTURE_KEYWORD_DEFINITIONS
from tests.unit.effects.record_builders import make_record

_KNOWN = frozenset({"flying", "toxic", "ward", "enchant", "protection"})

_KEYWORD_ENUM = """\
public enum Keyword {
    UNDEFINED("", SimpleKeyword.class, false, ""),
    FIRST_STRIKE("First strike", SimpleKeyword.class, true, "This creature deals combat damage."),
    AURA_SWAP("Aura swap", KeywordWithCost.class, false, "%s: You may exchange this Aura."),
    MAYFLASHCOST("MayFlashCost", KeywordWithCost.class, false, ""),
    ;
    protected final Class<? extends KeywordInstance<?>> type;
}
"""

_TYPE_LISTS = """\
[BasicTypes]
Plains
[CreatureTypes]
Time Lord:Time Lords
Human:Humans
[ArtifactTypes]
Treasure:Treasures
"""


def _resolution(*events):
    return make_record(payload=ResolutionPayload(events=tuple(events)))


def _write_forge(root, type_lists=_TYPE_LISTS, keyword_enum=_KEYWORD_ENUM):
    for relative, text in ((sov.TYPE_LISTS, type_lists), (sov.KEYWORD_ENUM, keyword_enum)):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class TestReadingOneRecord:
    def test_a_type_line_splits_into_tokens(self):
        assert type_tokens("Legendary Creature — Elf Warrior") == (
            "legendary", "creature", "elf", "warrior")
        assert subtypes_of(type_tokens("Legendary Creature - Elf Warrior")) == ("elf", "warrior")

    def test_subtypes_come_from_type_changes_tokens_and_contributions(self):
        resolution = _resolution(
            Event(type=EventType.TYPE_CHANGE, subjects=("E1",),
                  params={"types_added": ["creature", "golem", "legendary"],
                          "types_removed": ["human"]}),
            Event(type=EventType.TOKEN_CREATED, params={
                "count": 1, "characteristics": {"types": "Artifact - Treasure"}}),
        )
        continuous = make_record(
            RecordKind.CONTINUOUS,
            payload=ContinuousPayload(contributions=(
                Contribution(entity="E1", types=("=", "zombie", "-all-creature-types")),
            )),
        )
        assert subtypes_named(resolution) == {"golem", "human", "treasure"}
        assert subtypes_named(continuous) == {"zombie"}

    def test_keywords_are_forge_keywords_in_the_heads_spelling(self):
        record = _resolution(
            Event(type=EventType.KEYWORD_CHANGE, subjects=("E1",),
                  params={"keywords": ["ward:2", "protection from black", "toxic:1",
                                       "prevent all combat damage that would be dealt"]}),
            Event(type=EventType.TOKEN_CREATED, params={
                "count": 1, "characteristics": {"keywords": ["flying"]}}),
        )
        assert keywords_named(record, _KNOWN) == {"ward", "protection", "toxic", "flying"}

    def test_the_overlay_keywords_lead_in_their_own_order(self):
        assert ordered_keywords({"toxic", "flying", "bushido"}) == (
            *OVERLAY_KEYWORDS, "bushido", "toxic")


class TestTheScan:
    def test_the_subtypes_are_every_name_of_every_section_in_forges_order(self, tmp_path):
        lists = sov.scan(_write_forge(tmp_path))
        assert lists["SUBTYPES_CHANGED"] == ("plains", "time_lord", "human", "treasure")

    def test_the_keywords_are_the_overlay_ones_then_every_forge_keyword_alphabetically(
            self, tmp_path):
        keywords = sov.scan(_write_forge(tmp_path))["KEYWORDS_CHANGED"]
        assert keywords[: len(OVERLAY_KEYWORDS)] == OVERLAY_KEYWORDS
        assert keywords[len(OVERLAY_KEYWORDS):] == ("aura_swap", "mayflashcost")

    def test_a_forge_keyword_in_the_overlay_is_listed_once(self, tmp_path):
        keywords = sov.scan(_write_forge(tmp_path))["KEYWORDS_CHANGED"]
        assert keywords.count("first_strike") == 1

    def test_the_enums_undefined_entry_is_no_keyword(self):
        assert "" not in sov.forge_keywords(_KEYWORD_ENUM)

    def test_forge_keywords_are_read_in_the_normalized_spelling(self):
        assert sov.forge_keywords(_KEYWORD_ENUM) == {"first_strike", "aura_swap", "mayflashcost"}

    def test_the_written_module_reads_back(self, tmp_path):
        lists = {"SUBTYPES_CHANGED": ("goblin",), "KEYWORDS_CHANGED": ("flying",)}
        target = tmp_path / "vocabularies.py"
        target.write_text(sov.render(lists), encoding="utf-8")
        namespace: dict = {}
        exec(target.read_text(encoding="utf-8"), namespace)
        assert {name: namespace[name] for name in lists} == lists

    def test_the_command_writes_the_module_it_renders(self, tmp_path):
        forge = _write_forge(tmp_path / "forge")
        target = tmp_path / "vocabularies.py"
        sov.main(["--forge", str(forge), "--output", str(target)])
        assert target.read_text(encoding="utf-8") == sov.render(sov.scan(forge))


class TestTheCheckedInLists:
    def test_they_hold_every_name_the_gen3_fixture_sets(self):
        """The fixture is cut from the pilots the head was first surveyed on."""
        from effects.infrastructure.shard_io import read_shard
        from tests.unit.effects.builders import GEN3_RECORDS

        known = frozenset(
            normalize_keyword(name)
            for name in json.loads(FIXTURE_KEYWORD_DEFINITIONS.read_text(encoding="utf-8")))
        for record in read_shard(GEN3_RECORDS):
            assert subtypes_named(record) <= set(SUBTYPES_CHANGED), record.record_id
            assert keywords_named(record, known) <= set(KEYWORDS_CHANGED), record.record_id

    def test_the_overlay_keywords_lead_the_keyword_list(self):
        assert KEYWORDS_CHANGED[: len(OVERLAY_KEYWORDS)] == OVERLAY_KEYWORDS
        assert KEYWORDS_CHANGED == ordered_keywords(KEYWORDS_CHANGED)

    def test_the_subtypes_are_the_inputs_subtypes(self):
        assert SUBTYPES_CHANGED == SUBTYPES

    def test_no_name_is_listed_twice(self):
        assert len(set(SUBTYPES_CHANGED)) == len(SUBTYPES_CHANGED)
        assert len(set(KEYWORDS_CHANGED)) == len(KEYWORDS_CHANGED)


@pytest.mark.skipif(not FORGE.is_dir(), reason="no ../forge checkout")
def test_the_checked_in_module_is_the_scan_of_forge():
    """Rerun ``python scripts/scan_output_vocabularies.py`` after a Forge move that adds
    a type or a keyword; rewriting the module means retraining."""
    assert sov.OUTPUT.read_text(encoding="utf-8") == sov.render(sov.scan(FORGE))
