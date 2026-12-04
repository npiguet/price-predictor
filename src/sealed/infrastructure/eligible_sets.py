"""Enumerate sealed-legal MTG set codes from MTGJSON AllPrintings.json.

Used by ``sealed evaluate-scorer`` alone. The Java side opens pools from its
own list (``BoosterTemplates.eligibleSealedSets()``), read off Forge's edition
files, whose ``Booster=`` line is the same draft or play booster this module
reads from MTGJSON.
"""

from __future__ import annotations

import json
from pathlib import Path

MIN_BOOSTER_CARDS = 12
"""Minimum booster size for a set to be considered sealed-viable.

The same threshold Forge uses in ``AdventureEventData.isValidDraftBlock()`` and
the Java filter ``BoosterTemplates.eligibleSealedSets()`` applies to Forge's own
booster templates. Excludes historical sets (DRK, FEM, …) whose 8-card boosters
are too small to yield a real sealed pool.
"""

DRAFTABLE_BOOSTER_KINDS = ("draft", "play")
"""MTGJSON ``booster`` keys a sealed pool is opened from.

A play booster (MKM and later) replaces the draft booster and is drafted the
same way. Set, collector, aftermath and every other kind do not count.
"""


def eligible_sealed_sets(
    all_printings_path: Path = Path("resources/AllPrintings.json"),
) -> list[str]:
    """Return set codes eligible for sealed-format play.

    A set is eligible iff it is not an un-set (``type == "funny"``) and MTGJSON
    gives it a draft or a play booster that contains at least
    ``MIN_BOOSTER_CARDS`` (=12) cards. Its other booster kinds are ignored.

    Args:
        all_printings_path: Path to MTGJSON AllPrintings.json. Defaults to the
            standard location under ``resources/``.

    Returns:
        List of set codes (preserves source ordering).

    Raises:
        FileNotFoundError: If ``all_printings_path`` does not exist.
    """
    with open(all_printings_path, encoding="utf-8") as f:
        data = json.load(f)

    eligible: list[str] = []
    for set_code, set_info in data.get("data", {}).items():
        if not isinstance(set_info, dict):
            continue
        if set_info.get("type") == "funny":
            continue
        booster = set_info.get("booster") or {}
        if not isinstance(booster, dict):
            continue
        if any(
            _booster_card_count(booster.get(kind)) >= MIN_BOOSTER_CARDS
            for kind in DRAFTABLE_BOOSTER_KINDS
        ):
            eligible.append(set_code)

    return eligible


def _booster_card_count(template: object) -> int:
    """Return the total card count produced by one MTGJSON booster template.

    A ``booster.<kind>`` entry has a ``boosters`` list of variants, each with
    a ``contents`` dict mapping sheet names to card counts. All variants of a
    given set produce the same total, so we sum the first one. Returns ``0``
    when the template is absent or malformed (which disqualifies it).
    """
    if not isinstance(template, dict):
        return 0
    boosters = template.get("boosters")
    if not isinstance(boosters, list) or not boosters:
        return 0
    contents = boosters[0].get("contents") if isinstance(boosters[0], dict) else None
    if not isinstance(contents, dict):
        return 0
    total = 0
    for value in contents.values():
        if isinstance(value, int):
            total += value
    return total
