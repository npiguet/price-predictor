"""The record envelope's invariants.

The schema is frozen before collection, so these are contract rather than
implementation detail: a corpus written against a violated invariant cannot be
repaired without recollecting it. Among them: no policy verdict can be
represented in a playability payload, since the schema has no field for one,
and a rewrite's result vocabulary tracks Forge's own enum both ways.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from effects.domain.event_schema import Event, EventType
from effects.domain.provenance import ProvenanceKey
from effects.domain.records import (
    ActivationPayload,
    ChannelChange,
    CombatPayload,
    Contribution,
    Costs,
    EffectRecord,
    ForkKind,
    Moment,
    PlayabilityAttackersPayload,
    PlayabilityBlockersPayload,
    PlayabilityCheck,
    PlayabilitySubkind,
    RecordKind,
    RecordOrigin,
    ResolutionPayload,
    RewritePayload,
    RewriteResult,
    UnresolvedReason,
)
from tests.unit.effects.builders import JAVA_GOLDENS
from tests.unit.effects.record_builders import make_record as build_record
from tests.unit.forge_sources import FORGE_GAME, forge_source


class TestFlagSignatures:
    """The three signatures from the schema contract's flag table."""

    def test_an_interventional_resolution_is_both(self, make_record):
        record = make_record(interventional=True, fork=True)
        assert record.kind is RecordKind.RESOLUTION
        assert (record.interventional, record.fork) == (True, True)
        assert not record.is_probe

    def test_a_damage_step_probe_is_a_fork_that_intervened_in_nothing(
        self, make_record,
    ):
        record = make_record(kind=RecordKind.COMBAT, fork=True)
        assert (record.interventional, record.fork) == (False, True)
        assert record.is_probe

    def test_a_protection_fork_writes_records_of_any_kind(self, make_record):
        # FR-058: the fork is played on to the turn's end, so it records combat too.
        record = make_record(kind=RecordKind.COMBAT, interventional=True, fork=True)
        assert (record.interventional, record.fork) == (True, True)
        assert not record.is_probe

    def test_an_intervention_is_always_a_fork(self, make_record):
        with pytest.raises(ValueError, match="always a fork"):
            make_record(interventional=True, fork=False)

    def test_mirror_of_requires_the_fork_flag(self, make_record):
        with pytest.raises(ValueError, match="mirror_of"):
            make_record(kind=RecordKind.COMBAT, mirror_of="run.3.9")

    def test_an_unforked_combat_record_is_not_a_probe(self, make_record):
        assert not make_record(kind=RecordKind.COMBAT).is_probe

    def test_variant_of_requires_the_synthetic_flag(self, make_record):
        with pytest.raises(ValueError, match="variant_of"):
            make_record(variant_of="Serra Angel")


class TestLinkId:
    """``link_id`` joins the two halves of a resolution pair, where there is one."""

    def test_a_protection_fork_links_its_cost_half_as_a_live_one(self, make_record):
        record = make_record(
            moment=Moment.ACTIVATION,
            payload=ActivationPayload(costs=Costs()),
            interventional=True, fork=True, link_id="pair-1",
        )
        assert record.link_id == "pair-1"

    def test_a_cost_half_always_links(self, make_record):
        """Written at the cast, before the item's fate (FR-042a): its link
        promises an effect half that a countered item never writes."""
        record = make_record(
            moment=Moment.ACTIVATION,
            payload=ActivationPayload(costs=Costs(), events=()),
            link_id="pair-1",
        )
        assert record.link_id == "pair-1"

class TestActingAbility:
    """``ability`` names the acting line, where one line acts."""

    def test_combat_records_name_no_acting_line(self, make_record, ability_key):
        with pytest.raises(ValueError, match="no single acting line"):
            make_record(kind=RecordKind.COMBAT, ability=(ability_key,))

    def test_playability_records_name_no_acting_line(
        self, make_record, ability_key, snapshot,
    ):
        with pytest.raises(ValueError, match="no single acting line"):
            EffectRecord(
                record_id="run.3.11", run_id="run", timestamp="t",
                game_id="run.3.2", kind=RecordKind.PLAYABILITY,
                subkind=PlayabilitySubkind.ATTACKERS,
                actor_player="P0", state=snapshot,
                payload=PlayabilityAttackersPayload(),
                ability=(ability_key,),
            )


class TestAbilityUnresolved:
    """Why no key was found, where a line was looked for and not reached.

    An empty ``ability`` alone conflates two different things — the Monarch has
    no printed line in any tree and never will, while a resolver that cannot
    reach one is a bug — and that ambiguity is what let a broken resolver
    survive a whole eight-hour collection run without a single failure.
    """

    def test_an_unresolved_record_names_why(self, make_record):
        record = make_record(ability=(), ability_unresolved="engine_effect")
        assert record.ability_unresolved == "engine_effect"

    def test_a_record_cannot_both_name_a_line_and_fail_to_find_one(
        self, make_record,
    ):
        with pytest.raises(ValueError, match="could not find one"):
            make_record(ability_unresolved="unindexable")

    def test_a_kind_that_looks_for_no_line_reports_no_reason(self, make_record):
        with pytest.raises(ValueError, match="look for no acting line"):
            make_record(
                kind=RecordKind.COMBAT, ability=None,
                ability_unresolved="engine_effect",
            )

    def test_the_reason_comes_from_the_closed_vocabulary(self, make_record):
        with pytest.raises(ValueError, match="closed vocabulary"):
            make_record(ability=(), ability_unresolved="dunno")


class TestDiscriminators:
    def test_moment_belongs_to_the_resolution_kind(self, make_record):
        with pytest.raises(ValueError, match="moment is the resolution kind"):
            make_record(
                kind=RecordKind.COMBAT,
                moment=Moment.RESOLUTION,
                payload=CombatPayload(),
            )

    def test_a_resolution_without_a_moment_is_rejected(self, snapshot):
        with pytest.raises(ValueError, match="moment is the resolution kind"):
            EffectRecord(
                record_id="r.0.1", run_id="r", timestamp="t", game_id="r.0.1",
                kind=RecordKind.RESOLUTION, actor_player="P0", state=snapshot,
                payload=ResolutionPayload(),
            )

    def test_subkind_belongs_to_the_playability_kind(self, make_record):
        with pytest.raises(ValueError, match="subkind is the playability and turn-action"):
            make_record(
                kind=RecordKind.COMBAT,
                subkind=PlayabilitySubkind.DECISION,
                payload=CombatPayload(),
            )

    def test_the_payload_type_must_match_the_kind(self, make_record):
        with pytest.raises(ValueError, match="takes a ResolutionPayload"):
            make_record(moment=Moment.RESOLUTION, payload=CombatPayload())

    def test_the_payload_type_must_match_the_moment(self, make_record):
        with pytest.raises(ValueError, match="takes an? ActivationPayload"):
            make_record(moment=Moment.ACTIVATION, payload=ResolutionPayload())


#: The Java side of the contract. Read rather than mirrored in a constant,
#: because a mirrored list is a third copy to drift.
_JAVA_UNRESOLVED_REASON = (
    Path(__file__).resolve().parents[4]
    / "forge-connector" / "src" / "main" / "java" / "com" / "pricepredictor"
    / "connector" / "effects" / "UnresolvedReason.java"
)
_PYTHON_REASONS = {reason.value for reason in UnresolvedReason}


class TestTheUnresolvedVocabularyIsOneSet:
    """Every reason the collector writes is a reason the reader accepts.

    It was not. The collector learned to say ``granted_keyword`` and
    ``granted_trait`` -- a keyword or trait granted by something that keeps no
    back-reference to what granted it -- while ``UnresolvedReason`` still
    listed four values, so ``record_from_dict`` rejected every record carrying
    one. 187 of 391,168 records in a smoke corpus, spread over 17 of 32 shards,
    and the reader raises rather than skips: the first such record ends the
    read, which would have ended an eight-hour corpus at the first consumer.

    A closed vocabulary is the right shape -- an unrecognised reason should be
    loud, since the field exists to separate "no printed line exists" from "the
    resolver failed". What was missing is anything holding the two ends of it
    together, which is what this test is.
    """

    def _java_reasons(self) -> set[str]:
        """The wire name of every ``UnresolvedReason`` member the collector has."""
        source = _JAVA_UNRESOLVED_REASON.read_text(encoding="utf-8")
        return set(re.findall(
            r'^\s*[A-Z_]+\("([a-z_]+)"\)[,;]', source, re.MULTILINE,
        ))

    def test_the_collector_writes_no_reason_the_reader_rejects(self):
        java = self._java_reasons()
        assert java, "no UnresolvedReason members found; did the file move?"
        assert java <= _PYTHON_REASONS, (
            "the collector writes reasons the reader would reject: "
            f"{sorted(java - _PYTHON_REASONS)}"
        )

    def test_the_reader_accepts_no_reason_the_collector_never_writes(self):
        """The other direction, so a dead value cannot sit in the set unnoticed.

        A reason nothing writes reads as evidence that a resolver path exists
        when it does not.
        """
        assert _PYTHON_REASONS <= self._java_reasons(), (
            "the reader accepts reasons nothing writes: "
            f"{sorted(_PYTHON_REASONS - self._java_reasons())}"
        )


def test_python_and_java_spell_the_playability_checks_alike_in_order():
    """``failed_checks`` lists its entries in this order, so the order is pinned too."""
    source = _JAVA_UNRESOLVED_REASON.with_name("PlayabilityCheck.java").read_text(
        encoding="utf-8")
    java = re.findall(r'^\s*[A-Z_]+\("([a-z_]+)"\)[,;]', source, re.MULTILINE)
    assert java and tuple(java) == tuple(check.value for check in PlayabilityCheck)


def test_python_and_java_spell_the_turn_action_subkinds_alike():
    """A subkind the collector writes and the reader does not know fails the
    whole record's decode (the game-end marker once did)."""
    from effects.domain.records import TurnActionSubkind

    source = _JAVA_UNRESOLVED_REASON.with_name("TurnActionSubkind.java").read_text(
        encoding="utf-8")
    java = re.findall(r'^\s*[A-Z_]+\("([a-z_]+)"\)[,;]', source, re.MULTILINE)
    assert "game_end" in java
    assert tuple(java) == tuple(subkind.value for subkind in TurnActionSubkind)


class TestGen2Flags:
    """``random_player`` on every kind; ``what_if`` on legality records only (FR-031)."""

    @pytest.mark.parametrize("subkind", ["attackers", "blockers"])
    def test_a_legality_record_may_carry_what_if(self, make_record, subkind):
        record = make_record(**_legality(subkind), what_if=False)
        assert record.what_if is False

    def test_a_decision_record_never_carries_what_if(self, make_record):
        with pytest.raises(ValueError, match="what_if"):
            make_record(**_legality("decision"), what_if=True)

    def test_a_resolution_never_carries_what_if(self, make_record):
        with pytest.raises(ValueError, match="what_if"):
            make_record(what_if=True)


def _legality(subkind: str) -> dict:
    from effects.domain.records import (
        PlayabilityAttackersPayload,
        PlayabilityDecisionPayload,
        PlayabilitySubkind,
    )

    payloads = {
        "attackers": PlayabilityAttackersPayload(legal_attackers=("E1",)),
        "blockers": PlayabilityBlockersPayload(anchor_attacker="E1"),
        "decision": PlayabilityDecisionPayload(candidates=()),
    }
    return dict(
        kind=RecordKind.PLAYABILITY, ability=None,
        subkind=PlayabilitySubkind(subkind), payload=payloads[subkind],
    )


#: The line a replacement runs *instead*, keyed the way the record's own
#: ``ability`` field is.
_REPLACED_BY = ProvenanceKey(
    script_file="cardsfolder/l/leyline_of_the_void.txt",
    face=0, trait_kind="replacement", index_within_kind=0,
)


def _record(kind, payload, **overrides) -> EffectRecord:
    defaults: dict = {"record_id": "r.0.1", "run_id": "r", "game_id": "r.0.1"}
    defaults.update(overrides)
    return build_record(kind, payload=payload, **defaults)


#: Forge's own enum, in the sibling checkout the converter and the collector
#: both already assume (``collect_variants`` defaults to ``../forge``).
_REPLACEMENT_RESULT_JAVA = FORGE_GAME / "replacement" / "ReplacementResult.java"


def _java_replacement_results() -> tuple[str, ...]:
    """The enum members declared in ``ReplacementResult.java``.

    Parsed rather than hardcoded, so this test tracks the file instead of
    tracking a copy of it made on the day it was written.
    """
    source = _REPLACEMENT_RESULT_JAVA.read_text(encoding="utf-8")
    body = source.split("enum ReplacementResult", 1)[1].split("{", 1)[1]
    body = body.split("}", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    return tuple(
        member.strip() for member in body.split(",") if member.strip()
    )


def _snake(name: str) -> str:
    """``NotReplaced`` -> ``not_replaced``, the contract's spelling rule."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class TestRewriteResultTracksForge:
    """The closed vocabulary, pinned to the enum it mirrors -- both ways.

    A closed vocabulary with nothing holding its two ends together is the
    defect that cost a corpus this week: the collector learned two new reason
    values, the reader raised on every record carrying one, and 187 of 391,168
    records were lost to a file nobody thought to reread. ``result`` is closed
    for the same reasons ``ResolutionOutcome`` is, so it needs the tie the
    reasons did not have.

    Skipped rather than failed when the Forge checkout is absent: this repo is
    cloned on machines that do not carry its sibling, and a test that fails
    there teaches people to ignore it.
    """

    @pytest.fixture(scope="class")
    def java_members(self) -> tuple[str, ...]:
        forge_source(_REPLACEMENT_RESULT_JAVA)
        return _java_replacement_results()

    def test_every_forge_member_has_a_python_value(self, java_members):
        """Forge grows a sixth outcome -> the reader must learn it first."""
        assert java_members, "the enum body parsed as empty"
        missing = [
            name for name in java_members
            if _snake(name) not in {r.value for r in RewriteResult}
        ]
        assert not missing, (
            f"ReplacementResult declares {missing}, which RewriteResult has no "
            "value for; a record carrying one would raise on read"
        )

    def test_every_python_value_has_a_forge_member(self, java_members):
        """The other direction: a value Forge cannot produce is dead weight,
        and a stale one hides that the enum was renamed rather than extended."""
        expected = {_snake(name) for name in java_members}
        assert {r.value for r in RewriteResult} == expected

class TestRewrite:
    def test_a_substitution_rewrites_nothing_and_names_what_ran_instead(self):
        """An "exile it instead" replacement edits no parameter.

        Forge carries that out by running a different ability, so the event's
        map comes back untouched. ``outgoing`` is null and ``replaced_by``
        holds the line that ran -- which is the whole of what the record has to
        say, and none of it was representable before.
        """
        payload = RewritePayload(
            incoming=Event(type=EventType.ZONE_CHANGE, subjects=("E1",),
                           params={"to_zone": "graveyard"}),
            result=RewriteResult.REPLACED,
            replaced_by=(_REPLACED_BY,),
        )
        assert payload.outgoing is None
        assert payload.rewritten is False, "an arrived event left unedited, not unknown"
        assert payload.replaced_by == (_REPLACED_BY,)


class TestContributionChannels:
    """The ``+x`` / ``-x`` / ``=`` token grammar, read in one place."""

    def test_a_bare_token_is_gained_and_a_dashed_one_lost(self):
        contribution = Contribution(entity="E1", types=("Creature", "-Land", "Elf"))
        assert contribution.type_changes == ChannelChange(
            gained=("Creature", "Elf"), lost=("Land",), sets_outright=False,
        )

    def test_a_lone_equals_sets_the_line_outright_and_names_nothing(self):
        contribution = Contribution(entity="E1", colors=("=", "C"))
        assert contribution.color_changes == ChannelChange(
            gained=("C",), lost=(), sets_outright=True,
        )

    def test_the_keyword_channel_takes_the_dash_too(self):
        contribution = Contribution(entity="E1", keywords=("flying", "-haste"))
        assert contribution.keyword_changes == ChannelChange(
            gained=("flying",), lost=("haste",),
        )


class TestGen3Envelope:
    """The directed-fork signature and the ``turn_action`` kind."""

    def _tag(self):
        from effects.domain.fork_operation import ForkOperation
        from effects.domain.records import DirectedTag

        return DirectedTag("tougher", ForkOperation.PT)

    def test_a_directed_fork_is_a_non_interventional_fork_naming_its_rule(self):
        record = build_record(RecordKind.COMBAT, fork=True, aimed_at=("704.5f",),
                              directed=self._tag())
        assert record.directed.variant == "tougher"
        assert not record.is_probe

    @pytest.mark.parametrize("overrides", [
        {"fork": False, "aimed_at": ("704.5f",)},
        {"fork": True},
    ])
    def test_a_directed_tag_outside_the_signature_is_refused(self, overrides):
        with pytest.raises(ValueError, match="directed fork"):
            build_record(RecordKind.COMBAT, directed=self._tag(), **overrides)

    def test_an_interventional_record_cannot_be_directed(self):
        with pytest.raises(ValueError, match="directed fork"):
            build_record(RecordKind.RESOLUTION, fork=True, interventional=True,
                         aimed_at=("704.5f",), directed=self._tag())

    def test_a_turn_action_names_no_acting_line(self):
        from effects.domain.records import TurnActionSubkind

        record = build_record(RecordKind.TURN_ACTION, subkind=TurnActionSubkind.UNTAP)
        assert not record.has_act_line
        with pytest.raises(ValueError, match="no single acting line"):
            build_record(RecordKind.TURN_ACTION, ability=())

    def test_a_turn_action_takes_its_own_subkinds_only(self):
        with pytest.raises(ValueError, match="discriminator"):
            build_record(RecordKind.TURN_ACTION, subkind=PlayabilitySubkind.DECISION)
        with pytest.raises(ValueError, match="discriminator"):
            replace(build_record(RecordKind.TURN_ACTION), subkind=None)



def _golden(name: str, *, fork: bool) -> EffectRecord:
    """The first record of a Java golden whose ``fork`` flag is ``fork``."""
    import json

    from effects.infrastructure.record_codec import record_from_dict

    lines = (JAVA_GOLDENS / name).read_text(encoding="utf-8").splitlines()
    raw = next(raw for raw in map(json.loads, filter(str.strip, lines)) if raw["fork"] is fork)
    return record_from_dict(raw)


class TestRecordOrigin:
    """What produced a record, read off ``fork_kind`` and ``synthetic``."""

    @pytest.mark.parametrize(("golden", "fork", "origin"), [
        ("record-combat.jsonl", False, RecordOrigin.LIVE),
        ("record-intervention.jsonl", True, RecordOrigin.FORCED),
        ("record-combat-probe.jsonl", True, RecordOrigin.PROBE),
        ("record-protection-fork.jsonl", True, RecordOrigin.PROTECTION_FORK),
        ("record-directed-fork.jsonl", True, RecordOrigin.DIRECTED_FORK),
    ])
    def test_a_collected_record_s_origin_is_its_fork_kind_s(self, golden, fork, origin):
        assert _golden(golden, fork=fork).origin is origin

    def test_a_build_corpus_copy_is_synthetic(self):
        live = _golden("record-combat.jsonl", fork=False)
        copy = replace(live, record_id=f"{live.record_id}~pc0", synthetic=True)
        assert copy.origin is RecordOrigin.SYNTHETIC

    def test_a_fork_record_without_a_fork_kind_is_refused_not_guessed(self):
        old = replace(_golden("record-intervention.jsonl", fork=True), fork_kind=None)
        with pytest.raises(ValueError, match="names no fork_kind"):
            _ = old.origin

    @pytest.mark.parametrize("flags", [{"synthetic": True}, {}])
    def test_a_live_or_synthetic_record_carries_no_fork_kind(self, flags):
        live = _golden("record-combat.jsonl", fork=False)
        with pytest.raises(ValueError, match="collected fork record"):
            replace(live, fork_kind=ForkKind.PROBE, **flags)

    @pytest.mark.parametrize(("golden", "kind"), [
        ("record-combat-probe.jsonl", ForkKind.INTERVENTION),
        ("record-intervention.jsonl", ForkKind.PROBE),
        ("record-protection-fork.jsonl", ForkKind.DIRECTED),
        ("record-directed-fork.jsonl", ForkKind.PROTECTION),
    ])
    def test_a_fork_kind_outside_its_flag_signature_is_refused(self, golden, kind):
        with pytest.raises(ValueError, match=f"a {kind.value} fork's record carries"):
            replace(_golden(golden, fork=True), fork_kind=kind)


class TestGameEndRecord:
    """The effect half holding a game's outcome when no other record took it."""

    def _game(self) -> list[EffectRecord]:
        import json

        from effects.infrastructure.record_codec import record_from_dict

        lines = (JAVA_GOLDENS / "shard-game-end.jsonl").read_text(encoding="utf-8").splitlines()
        return [record_from_dict(json.loads(line)) for line in lines if line.strip()]

    def test_only_the_outcome_holding_half_is_one(self):
        """The golden game: a cost half, its resolved effect half, the
        game-end record and the marker."""
        game = self._game()
        assert [record.is_game_end_record for record in game] == [False, False, True, False]
        assert {event.type for event in game[2].payload.events} == {
            EventType.PLAYER_LOST, EventType.PLAYER_WON}

    def test_a_mana_record_names_its_line(self):
        """Its outcome is null too: it resolves no stack item."""
        mana = _golden("record-mana.jsonl", fork=False)
        assert mana.payload.outcome is None
        assert not mana.is_game_end_record

    def test_an_unkeyed_mana_record_is_not_one(self):
        """Empty ``ability``, no link and no outcome, but with a reason."""
        mana = _golden("record-mana.jsonl", fork=False)
        unkeyed = replace(mana, ability=(), ability_unresolved=UnresolvedReason.NO_CARD_STATE,
                          link_id=None)
        assert not unkeyed.is_game_end_record
        assert replace(unkeyed, ability_unresolved=None).is_game_end_record


class TestEffectHalf:
    """``is_effect_half``: a resolution record at its resolution moment."""

    def test_the_golden_game_has_two_effect_halves_one_acting(self):
        """A cost half, its effect half, the game-end record (an effect half
        that names no line) and the marker."""
        game = TestGameEndRecord()._game()
        assert [record.is_effect_half for record in game] == [False, True, True, False]
        assert [record.is_acting_effect_half for record in game] == [False, True, False, False]

    def test_a_fork_half_is_one(self):
        assert _golden("record-intervention.jsonl", fork=True).is_effect_half
