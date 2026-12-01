"""Reading a raw record dict, as the collector wrote it, without the record codec: the
fixture cutter (``fixture_records``) and the review checks (``gen3_review_checks_parts``)
scan shards of tens of gigabytes as dicts.

The two read with different policies, and each policy has its own name here:

- A missing member. The strict reads (``events``, ``entities``, ``is_observed_effect_half``,
  ``is_game_end``, ``is_playability``) index the members every record carries, so a
  malformed record raises; the fixture cutter reads these. The lenient reads
  (``payload_of``, ``events_of``, ``state_of``, ``entities_of``, ``phase_of``) take a
  missing or null member as empty; the review checks read these.
- A record with no acting key: ``acting_key`` is None, ``acting_key_or_empty`` an empty dict.
- Forks. ``is_effect_half`` takes a fork's half too. ``is_observed_effect_half`` (strict)
  and ``is_live_effect_half`` (lenient) leave out a record whose ``fork`` is set, while
  ``is_fork`` also counts a record whose ``interventional`` alone is set.
- A key's identity on its card. ``key_identity`` tells a charm's modes apart by their
  ``option``; ``key_position`` ignores it, so a mode's key sits where the charm's does.
"""

from __future__ import annotations

from collections.abc import Callable

#: A predicate over one raw record.
Test = Callable[[dict], bool]


# --- strict reads: a member every record carries is indexed ----------------------------


def events(record: dict) -> list[dict]:
    return record["payload"].get("events") or []


def entities(record: dict) -> list[dict]:
    return record["state"]["entities"]


def is_observed_effect_half(record: dict) -> bool:
    """An observed effect half: a resolution record at its resolution moment, no fork's."""
    return (record["kind"] == "resolution" and record.get("moment") == "resolution"
            and not record["fork"])


def is_game_end(record: dict) -> bool:
    return record["kind"] == "turn_action" and record.get("subkind") == "game_end"


def is_playability(record: dict, subkind: str) -> bool:
    """A ``playability`` record of ``subkind`` (``decision``, ``attackers``, ``blockers``)."""
    return record["kind"] == "playability" and record.get("subkind") == subkind


# --- acting keys --------------------------------------------------------------------------


def first_or_none(keys: list[dict] | None) -> dict | None:
    return keys[0] if keys else None


def acting_key(record: dict) -> dict | None:
    """The first provenance key of the ability the record is about, or None."""
    return first_or_none(record.get("ability"))


def first_or_empty(keys: list[dict] | None) -> dict:
    return keys[0] if keys else {}


def acting_key_or_empty(record: dict) -> dict:
    """The record's first acting key, or an empty dict."""
    return first_or_empty(record.get("ability"))


# --- lenient reads: a missing or null member reads as empty ------------------------------


def payload_of(record: dict) -> dict:
    return record.get("payload") or {}


def events_of(record: dict) -> list[dict]:
    return payload_of(record).get("events") or []


def state_of(record: dict) -> dict:
    return record.get("state") or {}


def entities_of(record: dict) -> list[dict]:
    return state_of(record).get("entities") or []


def phase_of(record: dict) -> str | None:
    return (state_of(record).get("global") or {}).get("phase")


def is_fork(record: dict) -> bool:
    return bool(record.get("fork")) or bool(record.get("interventional"))


def is_interventional_fork(record: dict) -> bool:
    """A fork that intervened (an intervention or a protection fork), not a directed one."""
    if not record.get("fork") or record.get("directed"):
        return False
    return bool(record.get("interventional"))


def is_effect_half(record: dict) -> bool:
    """A resolution record at its resolution moment, a fork's included."""
    return record.get("kind") == "resolution" and record.get("moment") == "resolution"


def is_live_effect_half(record: dict) -> bool:
    """An effect half whose record carries no ``fork`` flag."""
    return is_effect_half(record) and not record.get("fork")


def is_forced_half(record: dict) -> bool:
    """An interventional fork's effect half with no partner cost half: a forced play."""
    if record.get("directed") or not is_effect_half(record):
        return False
    if record.get("link_id") is not None:
        return False
    return bool(record.get("fork") and record.get("interventional"))


# --- a key's identity on its card ----------------------------------------------------------


def key_identity(key: dict) -> tuple:
    """A key's identity within its script file; ``built`` and a charm mode's ``option``
    are part of it."""
    built = key.get("built")
    return (key["face"], key["trait_kind"], key["index_within_kind"], key.get("option"),
            None if built is None else (built["kind"], built["index"]))


def key_position(key: dict) -> tuple:
    """Where a key sits on its card, ``built`` included (a saga's chapters share their
    keyword's key and differ only there) and a charm mode's ``option`` ignored."""
    built = key.get("built") or {}
    return (key["face"], key["trait_kind"], key["index_within_kind"],
            built.get("kind"), built.get("index"))
