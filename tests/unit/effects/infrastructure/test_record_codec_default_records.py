"""A record built with default members writes a line the strict gen-3 decode
reads: the writer puts every member :data:`gen3_members.ALWAYS` names on every
block, null where the domain value is None."""

from __future__ import annotations

import pytest

from effects.domain.records import (
    Candidate,
    ContinuousPayload,
    Contribution,
    Moment,
    PlayabilityAttackersPayload,
    PlayabilityBlockersPayload,
    PlayabilityDecisionPayload,
    PlayabilitySubkind,
    RecordKind,
    ResolutionPayload,
    TurnActionSubkind,
)
from effects.domain.state_snapshot import PlayerState, Refs
from effects.infrastructure.record_codec import record_from_dict, record_to_dict
from tests.unit.effects.record_builders import make_record, make_snapshot

_BUILDS = [
    pytest.param(RecordKind.RESOLUTION, {"moment": Moment.RESOLUTION}, id="resolution"),
    pytest.param(RecordKind.RESOLUTION, {"moment": Moment.ACTIVATION}, id="activation"),
    *(pytest.param(RecordKind.PLAYABILITY, {"subkind": subkind}, id=f"playability-{subkind.value}")
      for subkind in PlayabilitySubkind),
    *(pytest.param(RecordKind.TURN_ACTION, {"subkind": subkind}, id=f"turn-action-{subkind.value}")
      for subkind in TurnActionSubkind),
    *(pytest.param(kind, {}, id=kind.value) for kind in (
        RecordKind.COMBAT, RecordKind.CONTINUOUS, RecordKind.TRIGGER, RecordKind.REWRITE)),
]


@pytest.mark.parametrize(("kind", "overrides"), _BUILDS)
def test_a_default_record_writes_a_line_the_strict_decode_reads(kind, overrides):
    record = make_record(kind, **overrides)

    assert record_from_dict(record_to_dict(record)) == record


# ── a member the domain leaves None is written as null ──────────────────
# Each case is a hand-built block (no collector builds the member as None).


def _player_without_limit():
    return {"state": make_snapshot(players=(PlayerState(
        id="P0", life=20, hand=7, library=33, graveyard=0),))}


def _refs_without_targets():
    return {"state": make_snapshot(refs=Refs())}


def _contribution_without_abilities():
    return {"kind": RecordKind.CONTINUOUS, "payload": ContinuousPayload(
        contributions=(Contribution(
            entity="E1", pt_boost=(0, 0), keywords=(), types=(), colors=(), name="x"),))}


def _bare_candidate():
    return {"kind": RecordKind.PLAYABILITY, "payload": PlayabilityDecisionPayload(
        candidates=(Candidate(
            ability=(), can_play=True, affordable=True, has_legal_target=True),))}


def _unanchored_attackers():
    return {"kind": RecordKind.PLAYABILITY, "subkind": PlayabilitySubkind.ATTACKERS,
            "payload": PlayabilityAttackersPayload()}


def _blockers_without_must_block():
    return {"kind": RecordKind.PLAYABILITY, "subkind": PlayabilitySubkind.BLOCKERS,
            "payload": PlayabilityBlockersPayload(anchor_attacker="E1")}


def _half_without_conditions():
    return {"payload": ResolutionPayload(conditions_met=None, outcome=None)}


_HAND_BUILT = [
    pytest.param(_player_without_limit, id="player.max_land_plays"),
    pytest.param(_refs_without_targets, id="refs.targets_at_cast"),
    pytest.param(_contribution_without_abilities, id="contribution.abilities"),
    pytest.param(_bare_candidate, id="candidate.failed_checks"),
    pytest.param(_unanchored_attackers, id="attackers.anchor_attacker"),
    pytest.param(_blockers_without_must_block, id="blockers.must_block"),
    pytest.param(_half_without_conditions, id="effect half.conditions_met"),
]


@pytest.mark.parametrize("overrides", _HAND_BUILT)
def test_a_member_the_domain_leaves_none_is_written_and_read_back(overrides):
    record = make_record(**overrides())

    record_from_dict(record_to_dict(record))
