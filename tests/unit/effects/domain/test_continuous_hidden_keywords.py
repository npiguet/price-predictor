"""A continuous contribution's hidden keywords name no keyword column, so no label reads them.

Forge's hidden keywords are sentences about the card (``CARDNAME can't block.``),
not entries of the keyword list a column names. The review pilots' continuous
records carry two of them, ``CARDNAME can't block.`` and ``This card doesn't
untap during your next untap step.`` (Forge's other spellings, among them the
lure ones, are the card slot's bits: ``test_hidden_keyword_bits.py``). A
spelling that did name a keyword column would be read into the keyword labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from effects.domain.effect_targets import keyword_index
from effects.infrastructure.record_codec import record_from_dict
from effects.infrastructure.shard_io import read_shard
from tests.unit.effects.builders import GEN3_RECORDS

_LINES = Path(__file__).parents[3] / "fixtures" / "effects" / "continuous-lines.jsonl"


def _contribution_hidden_keywords() -> set[str]:
    with _LINES.open(encoding="utf-8") as lines:
        records = [record_from_dict(json.loads(line)) for line in lines if line.strip()]
    records += read_shard(GEN3_RECORDS)
    return {
        hidden
        for record in records
        for contribution in getattr(record.payload, "contributions", ())
        for hidden in contribution.hidden_keywords or ()
    }


#: What the 2026-11-23 pilot's continuous contributions carry (14 and 3 of them).
_PILOT = {"CARDNAME can't block.", "This card doesn't untap during your next untap step."}


def test_the_fixtures_contributions_carry_what_the_pilot_does() -> None:
    assert _contribution_hidden_keywords() == {"CARDNAME can't block."}


@pytest.mark.parametrize("hidden", sorted(_PILOT | _contribution_hidden_keywords()))
def test_no_hidden_keyword_of_a_contribution_names_a_keyword_column(hidden: str) -> None:
    assert keyword_index(hidden) is None
