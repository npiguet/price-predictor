"""Which rules category a record belongs to (024 FR-047, 024 FR-047a, 024 FR-048).

Curation balances its budget across these families (024 FR-049). A family
depends only on the record, its sidecars and, for an attackers or blockers
record, the manifest's ``legality_mode_counts``; the survey and write passes
both read that table, so they agree without coordinating:

==============  ===========================================================
kind            family
==============  ===========================================================
resolution      the acting line's ``script_api_type`` (a mode's own on an
                ``option`` line, 024 FR-005a)
trigger         ``Mode$`` of the trigger line's root segment, ``(no-mode)``
                when the script names none
continuous      the acting static line's ``script_api_type`` (its ``Mode$``)
rewrite         ``Event$`` of the replacement line's root segment
combat          the sorted set of damage-step keywords on the participants,
                ``none`` when they carry none
playability     024 FR-047a: the responsible static's ``Mode$``, else the first
                failing verdict bit (``decision``), or the rarest single
                static mode across ``forbidden`` (``attackers``/``blockers``)
==============  ===========================================================

Whatever the kind, a record acting through a keyword line belongs to that
keyword's family (024 FR-048): a ward trigger and a ward resolution both teach ward.
Combat and playability records are the exception, their families read first:
neither acts through a line. A record of the other kinds whose acting key no
sidecar line answers for is ``(no-text)``, as is a rewrite line naming no
``Event$``; a decision record with no candidate is ``none``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from types import MappingProxyType

from effects.domain.damage_step_keywords import KEYWORDS_BY_NAME, KeywordResolver
from effects.domain.provenance import ProvenanceKey, SidecarLookup
from effects.domain.records import (
    Candidate,
    EffectRecord,
    PlayabilityAttackersPayload,
    PlayabilityBlockersPayload,
    PlayabilityDecisionPayload,
    RecordKind,
)
from effects.domain.script_text import root_param

#: The legality table of a caller placing records without a manifest: every
#: mode counts zero, so a stacked restriction falls to its first mode by name.
NO_MODE_COUNTS: Mapping[str, int] = MappingProxyType({})


class FamilySentinel(StrEnum):
    """The families a record takes where its script names no rule of its own.

    A string enum, so a sentinel keys the manifest's family tables exactly as
    the bare string does.
    """

    NONE = "none"
    NO_MODE = "(no-mode)"
    #: An acting key no sidecar line answers for; the build keeps the record.
    NO_TEXT = "(no-text)"
    #: The ``decision`` families of 024 FR-047a, in verdict-bit order.
    CANNOT_PLAY = "cannot-play"
    UNAFFORDABLE = "unaffordable"
    NO_LEGAL_TARGET = "no-legal-target"


def _declared_mode(line) -> str | None:
    """The mode a static line declares: its keyword family, else ``Mode$``.

    The root segment is read before ``script_api_type`` because the two part
    company on a merged line.
    """
    keyword = line.keyword_display_name
    if keyword is not None:
        return keyword
    return root_param(line.script_text, "Mode") or line.script_api_type


def static_mode(keys: Iterable[ProvenanceKey], sidecars: SidecarLookup) -> str | None:
    line = sidecars.first_line(keys)
    return None if line is None else _declared_mode(line)


def candidate_family(candidate: Candidate, sidecars: SidecarLookup) -> str:
    """One ``decision`` candidate's family (024 FR-047a): the responsible static's
    mode, else the first false verdict bit, else ``none``."""
    if candidate.responsible_static:
        mode = static_mode(candidate.responsible_static, sidecars)
        if mode is not None:
            return mode
    if not candidate.can_play:
        return FamilySentinel.CANNOT_PLAY
    if not candidate.affordable:
        return FamilySentinel.UNAFFORDABLE
    if not candidate.has_legal_target:
        return FamilySentinel.NO_LEGAL_TARGET
    return FamilySentinel.NONE


def legality_modes(record: EffectRecord, sidecars: SidecarLookup) -> frozenset[str]:
    """Every single static mode restricting a creature on a legality record.

    A ``Mode$`` list (Pacifism's ``CantAttack,CantBlock``) is split; a keyword
    family is taken whole, since its name is not a mode list.
    """
    payload = record.payload
    if not isinstance(payload, PlayabilityAttackersPayload | PlayabilityBlockersPayload):
        raise TypeError(f"{type(payload).__name__} is not a legality payload")
    modes: set[str] = set()
    for entry in payload.forbidden:
        modes |= _entry_modes(entry, sidecars)
    return frozenset(modes)


def _entry_modes(entry, sidecars: SidecarLookup) -> set[str]:
    """The single modes one forbidden creature's responsible static declares."""
    if not entry.responsible_static:
        return set()
    line = sidecars.first_line(entry.responsible_static)
    if line is None:
        return set()
    declared = _declared_mode(line)
    if line.keyword_display_name is not None:
        return {declared}
    if not declared:
        return set()
    return {part.strip() for part in declared.split(",") if part.strip()}


def legality_family(modes: frozenset[str], mode_counts: Mapping[str, int]) -> str:
    """The rarest of ``modes`` by the corpus-wide ``mode_counts``, so stacked
    restrictions never found a family of their own; ties and modes the table
    does not count fall to the first mode by name."""
    if not modes:
        return FamilySentinel.NONE
    return min(modes, key=lambda mode: (mode_counts.get(mode, 0), mode))


def combat_family(record: EffectRecord, resolver: KeywordResolver) -> str:
    """The sorted set of damage-step keywords the participants carry."""
    found: set[str] = set()
    for entity in record.state.entities:
        # A last-known copy or a phased-out creature takes no part (702.26b).
        if entity.combat is None or not entity.on_battlefield:
            continue
        found |= resolver.keywords_of(entity) & KEYWORDS_BY_NAME.keys()
    return ",".join(sorted(found)) if found else FamilySentinel.NONE


def effect_family(
    record: EffectRecord, sidecars: SidecarLookup, *,
    resolver: KeywordResolver | None = None,
    legality_mode_counts: Mapping[str, int] = NO_MODE_COUNTS,
) -> str:
    """The rules category ``record`` belongs to (module docstring).

    ``resolver`` is passed in so a caller walking many records shares its
    memo. Every caller placing one dataset's records passes the same
    ``legality_mode_counts``, from its manifest. A ``decision`` record's
    family is its first candidate's: Java writes one candidate per record.
    """
    match record.kind:
        case RecordKind.COMBAT:
            return combat_family(record, resolver or KeywordResolver(sidecars))
        case RecordKind.PLAYABILITY:
            match record.payload:
                case PlayabilityDecisionPayload(candidates=(candidate, *_)):
                    return candidate_family(candidate, sidecars)
                case PlayabilityDecisionPayload():
                    return FamilySentinel.NONE
            return legality_family(
                legality_modes(record, sidecars), legality_mode_counts,
            )

    return _line_family(record, sidecars)


def _line_family(record: EffectRecord, sidecars: SidecarLookup) -> str:
    """The family of a record acting through a line: the keyword's, else the
    kind's own key of the first acting line."""
    line = sidecars.first_line(record.ability or ())
    if line is None:
        return FamilySentinel.NO_TEXT
    keyword = line.keyword_display_name
    if keyword is not None:
        return keyword
    match record.kind:
        case RecordKind.TRIGGER:
            return root_param(line.script_text, "Mode") or FamilySentinel.NO_MODE
        case RecordKind.REWRITE:
            return root_param(line.script_text, "Event") or FamilySentinel.NO_TEXT
    return line.script_api_type or FamilySentinel.NO_TEXT
