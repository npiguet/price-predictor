"""``BoardEdit.grant_keyword`` on a gen-3 board (research M5): a grant writes the
kept flag and the granted keyword line, and a keyword with no flag reaches the
model through its line alone."""

from __future__ import annotations

import pytest

from effects.domain.board_edits import BoardEdit
from tests.unit.effects.builders import GEN3_RECORDS


def _is_battlefield_creature_with_lines(entity) -> bool:
    return bool(entity.lines is not None and entity.on_battlefield and entity.is_creature)


def _plain_battlefield_creature(entity) -> bool:
    """A battlefield creature with lines and neither flying nor fear, granted or lined."""
    if not _is_battlefield_creature_with_lines(entity):
        return False
    flying_or_fear = {"flying", "fear"}
    granted = flying_or_fear & set(entity.granted_temporary.keywords)
    lined = {line.keyword for line in entity.lines} & flying_or_fear
    return not granted and not lined


@pytest.fixture(scope="module")
def gen3_creature():
    """A gen-3 fixture record and one battlefield creature on it with neither
    flying nor fear nor any line of either."""
    from effects.infrastructure.shard_io import read_shard

    for record in read_shard(GEN3_RECORDS):
        for entity in record.state.entities:
            if _plain_battlefield_creature(entity):
                return record, entity.id
    raise AssertionError("no gen-3 fixture creature without flying or fear")


def _granted(gen3_creature, *keywords):
    record, entity_id = gen3_creature
    board = BoardEdit(record)
    for keyword in keywords:
        board = board.grant_keyword(entity_id, keyword)
    return record, board.record.state.entity(entity_id), record.state.entity(entity_id)


def _flag(entity, record, keyword) -> float:
    from effects.domain.card_features import card_features, card_segments
    from effects.domain.kept_keyword_flags import KEPT_KEYWORD_FLAGS

    flags = card_features(entity, record)[card_segments(entity, record)["keyword_flags"]]
    return flags[KEPT_KEYWORD_FLAGS.index(keyword)]


class TestGrantingAKeywordOnGen3:
    def test_a_kept_keyword_gets_its_flag_and_a_granted_line(self, gen3_creature):
        from effects.domain.slot_lines import keyword_line_key, slot_lines

        record, granted, before = _granted(gen3_creature, "flying")
        added = granted.lines[len(before.lines):]
        assert [(line.keys, line.kind, line.granted, line.fragment) for line in added] == [
            ((), "keyword", True, "Flying")]
        assert keyword_line_key("Flying") in {line.key for line in slot_lines(granted)}
        assert _flag(granted, record, "flying") == 1.0
        assert _flag(before, record, "flying") == 0.0

    def test_a_keyword_without_a_flag_is_read_through_its_line_alone(self, gen3_creature):
        from effects.domain.card_features import card_features
        from effects.domain.kept_keyword_flags import KEPT_KEYWORD_FLAGS
        from effects.domain.slot_lines import keyword_line_key, slot_lines

        assert "fear" not in KEPT_KEYWORD_FLAGS
        record, granted, before = _granted(gen3_creature, "fear")
        assert card_features(granted, record) == card_features(before, record)
        assert keyword_line_key("Fear") in {line.key for line in slot_lines(granted)}

    @pytest.mark.parametrize("keyword, fragment", [
        ("first_strike", "First strike"),
        ("protection_from_green", "Protection from green"),
        ("unblockable", "CARDNAME can't be blocked."),
    ])
    def test_the_line_spells_the_keyword_as_forge_writes_it(
        self, gen3_creature, keyword, fragment,
    ):
        _record, granted, before = _granted(gen3_creature, keyword)
        assert granted.lines[len(before.lines):][-1].fragment == fragment

    def test_granting_twice_adds_one_line(self, gen3_creature):
        _record, granted, before = _granted(gen3_creature, "unblockable", "unblockable")
        assert len(granted.lines) == len(before.lines) + 1
        assert granted.granted_temporary.keywords.count("unblockable") == 1
