"""Checks over whole games and combats: lost games, rescue records, lethal damage."""

from __future__ import annotations

from collections import Counter

from _lib.raw_records import events_of, is_effect_half, is_fork, payload_of

from effects.infrastructure.record_codec import record_from_dict

from .model import Check, Line, TallyCheck

OUTCOME_EVENTS = ("player_lost", "player_won")


class MarkedGames(Check):
    """Games with a game-end marker and no `player_lost` or `player_won` in any live record."""

    def __init__(self) -> None:
        self.marked: set[str] = set()
        self.decided: set[str] = set()

    def feed(self, record: dict) -> None:
        game = record.get("game_id")
        if record.get("kind") == "turn_action" and record.get("subkind") == "game_end":
            self.marked.add(game)
        if not is_fork(record) and any(e.get("type") in OUTCOME_EVENTS for e in events_of(record)):
            self.decided.add(game)

    def lines(self) -> list[Line]:
        undecided = len(self.marked - self.decided)
        return [Line("marked-games-without-player-lost", undecided, len(self.marked))]


def _is_live_rescue(record: dict) -> bool:
    """A live effect half the writer made for the game's outcome: its own
    definition, ``EffectRecord.is_game_end_record``, not "an outcome-less half
    with no mana produced", which also takes a mana ability that made no mana."""
    if not is_effect_half(record) or is_fork(record):
        return False
    if payload_of(record).get("outcome") is not None:
        return False
    return record_from_dict(record).is_game_end_record


class RescueRecords(TallyCheck):
    """Rescue records (the game-end records) holding more than the outcome."""

    NAMES = ("rescue-records-holding-more-than-the-outcome",)

    def feed(self, record: dict) -> None:
        if not _is_live_rescue(record):
            return
        types = [e.get("type") for e in events_of(record)]
        extra = any(t not in OUTCOME_EVENTS for t in types)
        self.add("rescue-records-holding-more-than-the-outcome", extra)


def _damage_hits(events: list[dict]) -> list[tuple[str, int, bool]]:
    """(entity, amount, deathtouch) per entity of every `damage_dealt` event."""
    hits = []
    for event in events:
        if event.get("type") != "damage_dealt":
            continue
        params = event.get("params") or {}
        deathtouch = params.get("damage_type") == "deathtouch"
        subjects = event.get("subjects") or ()
        hits += [(s, params.get("amount", 0), deathtouch) for s in subjects if s.startswith("E")]
    return hits


def _left_play(events: list[dict]) -> set[str]:
    return {
        subject
        for event in events
        if event.get("type") in ("destroyed", "sacrificed", "zone_change")
        for subject in event.get("subjects") or ()
    }


def _is_battlefield_creature(entity) -> bool:
    if entity is None:
        return False
    return entity.on_battlefield and "creature" in entity.types


def _is_lethal(entity, amount: int, touched: bool) -> bool:
    if not _is_battlefield_creature(entity):
        return False
    return touched or amount >= entity.remaining_toughness


def _is_indestructible(entity) -> bool:
    """Whether the creature holds an Indestructible keyword line (702.12b: lethal damage
    does not destroy it)."""
    return any(
        line.kind == "keyword" and str(line.fragment).startswith("Indestructible")
        for line in entity.lines
    )


def _survivors(record: dict, lethal: set[str]) -> set[str]:
    """Lethal creatures that legitimately stay in play: regenerated (701.19) or
    indestructible (702.12b)."""
    regenerated = {
        subject for event in events_of(record) if event.get("type") == "regenerated"
        for subject in event.get("subjects") or ()
    }
    state = record_from_dict(record).state
    return {c for c in lethal if c in regenerated or _is_indestructible(state.entity(c))}


def lethal_creatures(record: dict) -> set[str]:
    """Battlefield creatures dealt damage at or past their toughness, or touched by deathtouch."""
    hits = _damage_hits(events_of(record))
    damage: Counter = Counter()
    for entity_id, amount, _ in hits:
        damage[entity_id] += amount
    touched = {entity_id for entity_id, _, deathtouch in hits if deathtouch}
    state = record_from_dict(record).state
    lethal = set()
    for entity_id, amount in damage.items():
        entity = state.entity(entity_id)
        if _is_lethal(entity, amount, entity_id in touched):
            lethal.add(entity_id)
    return lethal


def _is_natural_combat(record: dict) -> bool:
    if record.get("kind") != "combat" or record.get("synthetic"):
        return False
    return not is_fork(record)


class LethalCombat(TallyCheck):
    """Lethal creatures of natural combats with no death event, by whether the game ended."""

    GROUPS = ("game-ending-combat", "other-combat")
    NAMES = tuple(f"lethal-creatures-without-death[{group}]" for group in GROUPS)

    def feed(self, record: dict) -> None:
        if not _is_natural_combat(record):
            return
        events = events_of(record)
        lost = any(e.get("type") == "player_lost" for e in events)
        group = "game-ending-combat" if lost else "other-combat"
        died = _left_play(events)
        lethal = lethal_creatures(record)
        for creature in lethal - _survivors(record, lethal):
            self.add(f"lethal-creatures-without-death[{group}]", creature not in died)
