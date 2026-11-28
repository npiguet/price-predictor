"""Effect halves: Equip and fizzles."""

from __future__ import annotations

import re

from .model import (
    TallyCheck,
    entities_of,
    events_of,
    first_key,
    is_effect_half,
    payload_of,
    state_of,
)
from .sidecars import Sidecars

STAT_EVENTS = frozenset({"pt_change", "keyword_change", "ability_change", "control_change"})


def _is_live_half_of(record: dict, trait_kind: str) -> bool:
    if not is_effect_half(record) or record.get("fork"):
        return False
    return first_key(record).get("trait_kind") == trait_kind


_EQUIPPED_STATIC = re.compile(r"Mode\$ Continuous")
_EQUIPPED_AFFECTED = re.compile(r"Affected\$ Creature\.EquippedBy")
_ADDS_A_TRAIT = re.compile(r"\bAdd(?:Power|Toughness|Keyword|Ability|Trigger|StaticAbility)\$")
_CONDITIONAL = re.compile(r"\b(?:IsPresent|Condition\w*|CheckSVar)\$")


def _equipped_static_adds_a_trait(script_text: str) -> bool:
    """Whether a static line unconditionally gives the equipped creature power,
    toughness, a keyword or an ability: an attachment that changes nothing is
    a defect only for one of these."""
    return (
        bool(_EQUIPPED_STATIC.search(script_text) and _EQUIPPED_AFFECTED.search(script_text))
        and bool(_ADDS_A_TRAIT.search(script_text))
        and not _CONDITIONAL.search(script_text)
    )


class EquipHalves(TallyCheck):
    """Live keyword effect halves holding `attached`, with and without a stat change.

    The halves without one are counted only for Equipment whose script holds an
    unconditional static giving the equipped creature a trait: Equipment that
    triggers on attacks, restricts blocking or grants conditionally changes no
    characteristic on attaching, by its own text.
    """

    NAMES = ("equip-halves-with-stat-change", "equip-halves-without-stat-change")

    def __init__(self, sidecars: Sidecars) -> None:
        super().__init__()
        self.sidecars = sidecars

    def feed(self, record: dict) -> None:
        if not _is_live_half_of(record, "keyword"):
            return
        types = {e.get("type") for e in events_of(record)}
        if "attached" in types:
            has_stat = bool(types & STAT_EVENTS)
            self.add("equip-halves-with-stat-change", has_stat)
            if self._grants_a_trait(record):
                self.add("equip-halves-without-stat-change", not has_stat)

    def _grants_a_trait(self, record: dict) -> bool:
        """Whether the Equipment's script has a static unconditionally adding a trait."""
        data = self.sidecars.get(first_key(record).get("script_file", ""))
        return data is not None and any(
            line.get("line_kind") == "static"
            and _equipped_static_adds_a_trait(line.get("script_text") or "")
            for line in data["lines"]
        )


class FizzledHalves(TallyCheck):
    """Fizzled effect halves whose acting item shows no targets."""

    NAMES = ("fizzled-halves-with-zero-targets",)

    def feed(self, record: dict) -> None:
        if not is_effect_half(record) or payload_of(record).get("outcome") != "fizzled":
            return
        source = (state_of(record).get("refs") or {}).get("source")
        item = next((e for e in entities_of(record) if e.get("id") == source), None)
        extras = item.get("stack_extras") if item else None
        if extras is not None:
            self.add("fizzled-halves-with-zero-targets", not extras.get("targets"))
