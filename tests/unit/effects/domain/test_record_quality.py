"""The four record-quality rules build-corpus applies (FR-148)."""

from __future__ import annotations

import pytest

from effects.domain.event_schema import Event, EventType
from effects.domain.provenance import KeyResolution, ProvenanceKey
from effects.domain.record_quality import (
    QualityDefect,
    acting_text_defect,
    has_unattributed_events,
    quality_defect,
    unjoinable_key_defect,
)
from effects.domain.records import (
    CombatPayload,
    RecordKind,
    ResolutionPayload,
    TriggerPayload,
)


def _event(attributed_to=None):
    return Event(type=EventType.DAMAGE_DEALT, subjects=("P0",), attributed_to=attributed_to)


def test_a_clean_resolution_record_has_no_defect(make_record):
    assert quality_defect(make_record()) is None


def test_a_resolution_record_with_no_ability_is_a_defect(make_record):
    assert quality_defect(make_record(ability=())) == QualityDefect.NO_ABILITY
    assert quality_defect(make_record(ability=None)) == QualityDefect.NO_ABILITY


def test_a_combat_record_needs_no_ability(make_record):
    record = make_record(kind=RecordKind.COMBAT, payload=CombatPayload(events=(_event(),)))
    assert quality_defect(record) is None


def test_an_unresolved_attribution_is_not_a_defect(make_record):
    """The bracket collector records the events that happened inside the
    ability's own resolution. Attribution to a clause can fail while the
    outcome is still that ability's: on the real corpus 12.3% of resolution
    records with an acting ability have every event stamped ``unresolved`` and
    none of them is a dump, and another 1% carry a single unattributed side
    effect — a state-based-action death, a ``choice_made``, a ``tapped``.
    Refusing them threw away the "died" zone outcome along with the rest.
    """
    payload = ResolutionPayload(events=(_event("root"), _event("unresolved")))
    assert quality_defect(make_record(payload=payload)) is None


def test_an_unknown_attribution_is_not_a_defect(make_record):
    payload = ResolutionPayload(events=(_event(None),))
    assert quality_defect(make_record(payload=payload)) is None


def test_too_many_events_is_a_defect(make_record):
    payload = ResolutionPayload(events=tuple(_event("root") for _ in range(65)))
    assert quality_defect(make_record(payload=payload)) == QualityDefect.EVENT_FLOOD
    assert quality_defect(make_record(payload=payload), max_events=100) is None


def test_a_max_events_of_zero_means_no_cap_rather_than_refuse_everything(make_record):
    """Zero admits everything, the way ``CapHeap`` reads ``--text-cap 0``.

    ``build-corpus`` lists ``--max-events-per-record 0`` among the flags zero
    is a real setting for. Read as a literal ceiling it refused every record
    carrying a single event, so a build launched with it wrote an almost empty
    corpus and still exited 0.
    """
    payload = ResolutionPayload(events=tuple(_event("root") for _ in range(65)))
    assert quality_defect(make_record(payload=payload), max_events=0) is None


def test_no_ability_wins_over_the_event_flood(make_record):
    payload = ResolutionPayload(events=tuple(_event("root") for _ in range(65)))
    assert quality_defect(make_record(ability=(), payload=payload)) == QualityDefect.NO_ABILITY


def test_a_combat_record_with_an_unresolved_event_survives(make_record):
    """Nothing resolves in a damage step, so the collector stamps every combat
    event ``unresolved`` by design — the cause lives in ``cause``. Refusing on
    that took 98.9% of the combat records in the real corpus."""
    payload = CombatPayload(events=(_event("unresolved"),))
    assert quality_defect(make_record(kind=RecordKind.COMBAT, payload=payload)) is None


def test_has_unattributed_events_sees_an_unresolved_event_of_any_kind(make_record):
    """The watch statistic the refusal became. Any kind, so the manifest's
    count is over the whole corpus rather than over the kinds a rule happened
    to reach."""
    assert has_unattributed_events(
        make_record(payload=ResolutionPayload(events=(_event("root"), _event("unresolved"))))
    )
    assert has_unattributed_events(
        make_record(kind=RecordKind.COMBAT, payload=CombatPayload(events=(_event("unresolved"),)))
    )


def test_has_unattributed_events_is_false_for_a_fully_attributed_record(make_record):
    assert not has_unattributed_events(
        make_record(payload=ResolutionPayload(events=(_event("root"), _event(None))))
    )
    assert not has_unattributed_events(make_record(payload=ResolutionPayload()))


# ── the third rule: a resolution record whose acting keys carry no text ──


def _resolver(**by_kind):
    """``trait_kind -> KeyResolution`` stands in for the sidecar cache."""
    def resolve(key: ProvenanceKey) -> KeyResolution:
        return by_kind[key.trait_kind]
    return resolve


def test_a_record_acting_through_a_rendered_line_is_kept(make_record):
    assert acting_text_defect(make_record(), _resolver(spell=KeyResolution.LINE)) is None


def test_a_record_acting_only_through_dropped_keys_is_refused(make_record, ability_key):
    keys = (ProvenanceKey(ability_key.script_file, 0, "trigger", 1),)
    assert acting_text_defect(
        make_record(ability=keys), _resolver(trigger=KeyResolution.DROPPED)
    ) == QualityDefect.NO_ACTING_TEXT


def test_a_permanent_spell_s_resolution_is_kept(make_record, ability_key):
    """Story 6 acceptance 4 (FR-059): a creature resolves through its implicit
    cast spell, the face's first spell trait, which no line carries; the
    record is kept, keyed to the permanent's card by that key."""
    assert ability_key.trait_kind == "spell" and ability_key.index_within_kind == 0
    assert acting_text_defect(
        make_record(), _resolver(spell=KeyResolution.DROPPED)
    ) is None


def test_a_later_dropped_spell_trait_is_no_permanent_spell(make_record, ability_key):
    keys = (ProvenanceKey(ability_key.script_file, 0, "spell", 1),)
    assert acting_text_defect(
        make_record(ability=keys), _resolver(spell=KeyResolution.DROPPED)
    ) == QualityDefect.NO_ACTING_TEXT


def test_an_unconverted_script_counts_as_no_text(make_record):
    assert acting_text_defect(
        make_record(), _resolver(spell=KeyResolution.UNCONVERTED)
    ) == QualityDefect.NO_ACTING_TEXT


def test_a_key_in_a_tree_the_run_was_not_given_counts_as_no_text(make_record):
    """An altered-card key on a run without ``--altered-card-scripts`` resolves to no
    text, as a script never converted does."""
    assert acting_text_defect(
        make_record(), _resolver(spell=KeyResolution.UNCONFIGURED_TREE)
    ) == QualityDefect.NO_ACTING_TEXT


def test_a_runtime_only_key_keeps_the_record(make_record):
    """Level up, bestow and scavenge add a spell the script never declared; its
    text sits on a keyword line the join does not reach yet, so the record stays."""
    assert acting_text_defect(
        make_record(), _resolver(spell=KeyResolution.RUNTIME_ONLY)
    ) is None


def test_one_rendered_key_among_dropped_ones_keeps_the_record(make_record, ability_key):
    keys = (ability_key, ProvenanceKey(ability_key.script_file, 0, "trigger", 0))
    resolve = _resolver(spell=KeyResolution.DROPPED, trigger=KeyResolution.LINE)
    assert acting_text_defect(make_record(ability=keys), resolve) is None


def test_only_resolution_records_are_subject_to_the_rule(make_record):
    record = make_record(kind=RecordKind.COMBAT, payload=CombatPayload())
    assert acting_text_defect(record, _resolver()) is None


# ── the fourth rule: an acting key the sidecar cannot place ─────────────


def _unjoinable(key: ProvenanceKey) -> KeyResolution:
    raise KeyError(f"{key} appears in neither list")


def test_a_record_acting_through_an_unjoinable_key_is_refused(make_record):
    assert unjoinable_key_defect(make_record(), _unjoinable) == QualityDefect.UNJOINABLE_KEY


def test_one_unjoinable_key_among_joinable_ones_refuses_the_record(make_record, ability_key):
    """A charm cast through Flashback carries its mode key beside keys that join."""
    mode = ProvenanceKey(ability_key.script_file, 0, "keyword", 0, option=0)

    def resolve(key: ProvenanceKey) -> KeyResolution:
        if key.option is not None:
            raise KeyError("no line carries a keyword mode")
        return KeyResolution.LINE

    record = make_record(ability=(ability_key, mode))
    assert unjoinable_key_defect(record, resolve) == QualityDefect.UNJOINABLE_KEY


def test_every_answer_the_join_gives_keeps_the_record(make_record):
    for answer in KeyResolution:
        assert unjoinable_key_defect(make_record(), _resolver(spell=answer)) is None


def test_the_unjoinable_rule_reaches_every_kind_with_an_acting_ability(
    make_record, ability_key,
):
    """The surface builder joins a trigger's acting keys too, and would raise."""
    trigger = make_record(
        kind=RecordKind.TRIGGER, ability=(ability_key,),
        payload=TriggerPayload(event=_event(), fired=True),
    )
    assert unjoinable_key_defect(trigger, _unjoinable) == QualityDefect.UNJOINABLE_KEY
    assert unjoinable_key_defect(
        make_record(kind=RecordKind.COMBAT, payload=CombatPayload(), ability=None),
        _unjoinable,
    ) is None


def test_a_decision_candidate_acting_through_an_unjoinable_key_is_refused(
    make_record, ability_key,
):
    """A decision's ``[ACT]`` reads its candidate, so the candidate's key joins."""
    from effects.domain.records import (
        Candidate,
        PlayabilityDecisionPayload,
        PlayabilitySubkind,
    )

    decision = make_record(
        kind=RecordKind.PLAYABILITY, subkind=PlayabilitySubkind.DECISION, ability=None,
        payload=PlayabilityDecisionPayload(candidates=(Candidate(
            ability=(ability_key,), can_play=True, affordable=True,
            has_legal_target=True,
        ),)),
    )
    assert unjoinable_key_defect(decision, _unjoinable) == QualityDefect.UNJOINABLE_KEY


# ── the third rule, beyond resolutions: no sidecar, no acting text ──────


def _trigger(make_record, *keys):
    return make_record(
        kind=RecordKind.TRIGGER, ability=keys,
        payload=TriggerPayload(event=_event(), fired=True),
    )


def _decision(make_record, *keys):
    from effects.domain.records import (
        Candidate,
        PlayabilityDecisionPayload,
        PlayabilitySubkind,
    )

    return make_record(
        kind=RecordKind.PLAYABILITY, subkind=PlayabilitySubkind.DECISION, ability=None,
        payload=PlayabilityDecisionPayload(candidates=(Candidate(
            ability=keys, can_play=True, affordable=True, has_legal_target=True,
        ),)),
    )


@pytest.mark.parametrize("answer", [
    KeyResolution.UNCONVERTED, KeyResolution.UNCONFIGURED_TREE, KeyResolution.AMBIGUOUS,
])
def test_a_trigger_or_decision_whose_keys_resolve_to_no_sidecar_is_refused(
    make_record, ability_key, answer,
):
    resolve = _resolver(spell=answer)
    assert acting_text_defect(_trigger(make_record, ability_key), resolve) == (
        QualityDefect.NO_ACTING_TEXT)
    assert acting_text_defect(_decision(make_record, ability_key), resolve) == (
        QualityDefect.NO_ACTING_TEXT)


@pytest.mark.parametrize("answer", [
    KeyResolution.LINE, KeyResolution.DROPPED, KeyResolution.RUNTIME_ONLY,
])
def test_a_trigger_with_text_or_a_by_design_textless_key_is_kept(
    make_record, ability_key, answer,
):
    """``DROPPED`` and ``RUNTIME_ONLY`` are answers the join gives on purpose:
    no sidecar is missing, so no record is refused for them off resolutions."""
    assert acting_text_defect(_trigger(make_record, ability_key), _resolver(spell=answer)) is None


def test_one_resolved_key_among_missing_ones_keeps_a_trigger(make_record, ability_key):
    other = ProvenanceKey(ability_key.script_file, 0, "trigger", 0)
    resolve = _resolver(spell=KeyResolution.UNCONVERTED, trigger=KeyResolution.LINE)
    assert acting_text_defect(_trigger(make_record, ability_key, other), resolve) is None
