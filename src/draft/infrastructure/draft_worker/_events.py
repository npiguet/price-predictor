"""What the worker prints: one marked line of JSON per event, among Forge's own output
(contracts/worker-protocol.md, contracts/pick-protocol.md)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from draft.domain.draft_record import Booster, DraftGeometry

_TRANSCRIPT = "<<DRAFT-EVENT-JSON>>"
_PICK_REQUEST = "<<DRAFT-PICK-REQUEST>>"
_ABANDONED = "<<DRAFT-ABANDONED>>"

#: A live draft's shape; the Java worker holds the same two numbers.
_LIVE_POD_SIZE = 8
LIVE_PACKS = 3


class MalformedPickRequest(ValueError):
    """The worker asked for a pick in a way nothing can answer; it waits forever."""


class DraftTranscript:
    """One finished draft as the worker printed it: every booster and who drafted, no
    decks. A malformed one raises where a part of it is read."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    @property
    def draft_id(self) -> str:
        return self._payload["draft_id"]

    @property
    def agents(self) -> list[str]:
        """The agent name of each drafter, by seat."""
        return [drafter["agent"] for drafter in self._payload["drafters"]]

    @property
    def boosters(self) -> list[Booster]:
        return [Booster(set_code=b["set_code"], picks=list(b["picks"]))
                for b in self._payload["boosters"]]

    def draft_pools(self) -> list[list[str]]:
        """The cards each drafter took, by seat."""
        boosters = self.boosters
        return DraftGeometry.of_pod(len(self.agents), boosters).draft_pools(boosters)


@dataclass(frozen=True)
class PickRequest:
    """The worker waits for the card one model-piloted drafter takes (data-model §2.1).

    ``pack`` holds the names left in the pack, in the order the worker lists them;
    ``set_code`` is informational.
    """

    draft_id: str
    seat: int
    agent: str
    pod_size: int
    pack_number: int
    pick_number: int
    set_code: str
    pack: list[str]


@dataclass(frozen=True)
class Abandoned:
    """The worker gave up a draft over an answer it could not use (data-model §2.3)."""

    draft_id: str
    reason: str


def parse_event(line: str) -> DraftTranscript | PickRequest | Abandoned | None:
    """The event a stdout line carries; ``None`` for Forge's own output and for a
    transcript or notice that is no JSON object. Raises :class:`MalformedPickRequest`."""
    if line.startswith(_PICK_REQUEST):
        return _pick_request(_json_object(line[len(_PICK_REQUEST):]))
    if line.startswith(_TRANSCRIPT):
        payload = _json_object(line[len(_TRANSCRIPT):])
        return None if payload is None else DraftTranscript(payload)
    if line.startswith(_ABANDONED):
        payload = _json_object(line[len(_ABANDONED):])
        return None if payload is None else Abandoned(
            str(payload.get("draft_id", "")), str(payload.get("reason", "")))
    return None


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _pick_request(payload: dict[str, Any] | None) -> PickRequest:
    if payload is None:
        raise MalformedPickRequest("malformed pick request: not a JSON object")
    try:
        request = PickRequest(
            draft_id=str(payload["draft_id"]),
            seat=int(payload["seat"]),
            agent=str(payload["agent"]),
            pod_size=int(payload["pod_size"]),
            pack_number=int(payload["pack_number"]),
            pick_number=int(payload["pick_number"]),
            set_code=str(payload.get("set_code", "")),
            pack=[str(card) for card in payload["pack"]],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedPickRequest(f"malformed pick request: {exc}") from exc
    _check_live_geometry(request)
    _check_pick(request)
    return request


def _check_live_geometry(request: PickRequest) -> None:
    if request.pod_size != _LIVE_POD_SIZE:
        raise MalformedPickRequest(
            f"pick request pod_size {request.pod_size} != live pod size {_LIVE_POD_SIZE}")
    if not 1 <= request.pack_number <= LIVE_PACKS:
        raise MalformedPickRequest(
            f"pick request pack_number {request.pack_number} out of range 1..{LIVE_PACKS}")


def _check_pick(request: PickRequest) -> None:
    if request.pick_number < 1:
        raise MalformedPickRequest(f"pick request pick_number {request.pick_number} < 1")
    if not request.pack:
        raise MalformedPickRequest("pick request has an empty pack")
