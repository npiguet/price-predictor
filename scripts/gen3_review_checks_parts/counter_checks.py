"""Random-seat counterspells: stack-targeting scripts the seat cast, countered or not."""

from __future__ import annotations

import re

from .model import (
    TallyCheck,
    entities_of,
    events_of,
    first_key,
    is_effect_half,
    key_tuple,
    state_of,
)
from .sidecars import Sidecars

STACK_APIS = re.compile(
    r"\b(?:SP|AB|DB)\$ (?:Counter|CopySpellAbility|ChangeTargets|ControlSpell)\b"
)
#: "Counter ... unless its controller pays": a paid cost (118.12) leaves the spell uncountered.
UNLESS_COST = re.compile(r"\bUnlessCost\$")

TARGET_KINDS = ("stack-card-target", "spell-target")


def target_kind(record: dict) -> str:
    """``stack-card-target``: a target that is a stack card (the random seat's draw) while
    ``targets_on_stack`` names no spell; else ``spell-target``."""
    refs = state_of(record).get("refs") or {}
    zones = {e.get("id"): e.get("zone") for e in entities_of(record)}
    targets = refs.get("targets_at_cast") or refs.get("targets") or []
    on_stack_card = any(zones.get(t) == "stack" for t in targets)
    if on_stack_card and not refs.get("targets_on_stack"):
        return "stack-card-target"
    return "spell-target"


def _is_random_seat_live_half(record: dict) -> bool:
    if not is_effect_half(record) or record.get("fork"):
        return False
    return bool(record.get("random_seat"))


class CounterHalves(TallyCheck):
    """Random-seat effect halves of stack-targeting scripts, with and without `spell_countered`."""

    NAMES = tuple(
        f"counter-halves-random-seat-{outcome}[{target}]"
        for target in TARGET_KINDS
        for outcome in ("countered", "not-countered")
    )

    def __init__(self, sidecars: Sidecars) -> None:
        super().__init__()
        self.sidecars = sidecars

    def feed(self, record: dict) -> None:
        if not _is_random_seat_live_half(record):
            return
        text = self._acting_line_text(first_key(record))
        if STACK_APIS.search(text):
            countered = any(e.get("type") == "spell_countered" for e in events_of(record))
            if not countered and UNLESS_COST.search(text):
                return
            target = target_kind(record)
            self.add(f"counter-halves-random-seat-countered[{target}]", countered)
            self.add(f"counter-halves-random-seat-not-countered[{target}]", not countered)

    def _acting_line_text(self, key: dict) -> str:
        """The script text of the line ``key`` names, its sub-ability chain included;
        empty where the sidecar does not hold the line. A card's other lines never
        select it: a creature's tap ability is not its counterspell."""
        data = self.sidecars.get(key["script_file"]) if key else None
        if data is None:
            return ""
        wanted = key_tuple(key)
        return next((
            line.get("script_text") or "" for line in data["lines"]
            if any(key_tuple(declared) == wanted for declared in line["provenance"])
        ), "")
