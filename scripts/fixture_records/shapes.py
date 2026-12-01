"""Reading a raw record dict (as the collector wrote it) the way every
category reads it, beyond the strict reads of ``_lib.raw_records``: its acting
key's kind, its decision candidate, the lines and keywords of its entities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from _lib.raw_records import acting_key, entities, first_or_none, is_playability


def subjects(event: dict) -> list[str]:
    return event.get("subjects") or []


def params(event: dict) -> dict:
    return event.get("params") or {}


def entities_by_id(record: dict) -> dict[str, dict]:
    return {entity["id"]: entity for entity in entities(record)}


def players(record: dict) -> list[dict]:
    return record["state"]["players"]


def global_state(record: dict) -> dict:
    return record["state"]["global"]


def acting_kind(record: dict) -> str | None:
    key = acting_key(record)
    return key["trait_kind"] if key is not None else None


def candidate(record: dict) -> dict | None:
    """A decision record's one candidate."""
    if not is_playability(record, "decision"):
        return None
    candidates = record["payload"].get("candidates") or ()
    return candidates[0] if candidates else None


def candidate_key(record: dict) -> dict | None:
    """A decision record's one candidate's first key."""
    found = candidate(record)
    return first_or_none(found.get("ability")) if found is not None else None


def failed_checks(found: dict) -> list[str]:
    return [entry["check"] for entry in found.get("failed_checks") or ()]


def lines(entity: dict) -> list[dict]:
    return entity.get("lines") or []


def fragments(entity: dict) -> list[str]:
    """The keyword lines' fragments, lower-cased (``ward:2``, ``flying``)."""
    return [str(line.get("fragment") or "").lower() for line in lines(entity)
            if line["kind"] == "keyword"]


def has_keyword(entity: dict, *names: str) -> bool:
    return any(fragment.split(":", 1)[0] in names for fragment in fragments(entity))


def on_battlefield(entity: dict) -> bool:
    return entity.get("zone") == "battlefield" and entity.get("role") is None


def battlefield(record: dict) -> Iterator[dict]:
    return (entity for entity in entities(record) if on_battlefield(entity))


def is_creature(entity: dict) -> bool:
    return "creature" in (entity.get("types") or ())


def is_death(event: dict, *, unresolved: bool = True) -> bool:
    """A battlefield-to-graveyard move (no clause's doing, by default)."""
    if event["type"] != "zone_change":
        return False
    moved = params(event)
    if moved.get("from_zone") != "battlefield" or moved.get("to_zone") != "graveyard":
        return False
    return not unresolved or event.get("attributed_to") == "unresolved"


def deaths(found: Iterable[dict] | None, *, unresolved: bool = True) -> set[str]:
    """Subjects of battlefield-to-graveyard moves (no clause's doing, by default)."""
    return {subject for event in found or () if is_death(event, unresolved=unresolved)
            for subject in subjects(event)}
