"""Detector family ``continuous_contribution``: what a static ability does to the board.

A ``continuous`` record lists, per affected entity, what the acting static
contributes: a P/T boost, keywords, types, colours. A rule about a layer's
effect is on its ``fires`` polarity when some contribution carries it, and on its
near miss when the static applies to the board and contributes nothing of it.
The near miss is counted only where a scoping parameter (``SCOPES``) says
which statics the rule speaks for: without one, every static of the corpus
contributing something else would be a near miss of every rule.

Parameters:

- ``field`` (required): ``pt`` (a boost or a set base), ``keywords``,
  ``types`` or ``colors``;
- ``value``: a keyword, type or colour the contribution must name (``flying``,
  ``artifact``, ``U``), compared without case; a leading ``-`` names a
  removal, a lone ``=`` a characteristic set outright; with ``field = pt``,
  ``=`` for a base set outright (layer 7a-b) and ``+`` for a boost (7c),
  either by default;
- ``source_token_kind``: the static's source is a token of this kind (a
  Monster or a Royal Role, rule 111.10), found as ``outcome_event``'s is: a
  ``continuous`` record names no source, so its host is the battlefield entity
  made from or printed by the static's script file;
- ``counter_condition``: the static is conditioned on its host's counters of
  this type (``LEVEL``: a leveler's ``IsPresent$ Card.Self+counters_GE4_LEVEL``),
  read off the condition keys of the static's root segment (``IsPresent$``,
  ``Condition…$``, ``CheckSVar$``), never its ``Affected$`` selector; counter
  types in ``normalize_counter_type``'s spelling;
- ``source_keyword``: the static's card prints this keyword on any of its
  lines (a bestow Aura's enchanted-creature static, a soulbond pair's
  static), read off its sidecar as ``outcome_event`` reads it;
- ``script_param``: the static's root segment holds this parameter, a name or
  a name -> value map as ``outcome_event`` reads it (``{"Condition":
  "MaxSpeed"}``, ``{"IsPresent": "Card.Self+IsSolved"}``);
- ``affected_face_state``: only contributions to an entity in this gen-3 face
  state count, on either polarity (a flipped permanent, a face-down one);
- ``designation``: the contribution is the work of a gen-3 designation
  (``suspected``): a contribution counts on the ``fires`` polarity only to an
  entity holding it, and the near miss is the static contributing nothing to
  an entity lacking it.

The condition entity is the static's host (``acting_line.source_ids``: a
``continuous`` record names no source, so the battlefield entity printed by
or made from the static's script file); the outcome entities are the
contributions' entities, those carrying the contribution on the ``fires``
polarity, every one the static applies to on the near miss.

Prior art: ``effect_targets`` derives the P/T, keyword, type and colour
targets of a ``continuous`` record from the same contributions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from effects.domain.keyword_names import normalize_keyword
from effects.domain.provenance import SidecarLookup
from effects.domain.records import Contribution, EffectRecord, RecordKind
from effects.domain.rule_catalogue import Polarity
from effects.domain.rule_detectors import EventlessFamily, FamilyMatch, Matcher, register
from effects.domain.rule_detectors import declared_values as dv
from effects.domain.rule_detectors.acting_line import (
    acting_line,
    acting_root_params,
    card_has_keyword,
    script_params_match,
    source_ids,
    source_is_token_of_kind,
)
from effects.domain.rule_detectors.entity_facts import has_designation, has_face_state
from effects.domain.script_text import params, root
from effects.domain.state_snapshot import normalize_counter_type

FIELDS = frozenset({"pt", "keywords", "types", "colors"})

#: A counter count a static's condition reads: ``counters_GE4_LEVEL`` in a
#: selector, ``CardCounters.LEVEL`` in a count.
COUNTER_READ = re.compile(
    r"counters_[A-Z]{2}\w*?_([A-Za-z0-9]+)|CardCounters\.([A-Za-z0-9]+)")

#: The root-segment keys that gate whether a static applies at all. An
#: ``Affected$`` selector reading counters (each creature with a +1/+1 counter
#: has vigilance) says what the static applies to, not whether it is on.
_CONDITION_KEYS = ("IsPresent", "Condition", "CheckSVar", "CheckSecondSVar")


def condition_counter_types(script_text: str | None) -> frozenset[str]:
    """The counter types a static's condition reads, in ``normalize_counter_type``'s
    spelling; empty for a static no counter count turns on."""
    if not script_text:
        return frozenset()
    gates = [value for key, value in params(root(script_text)).items()
             if key.startswith(_CONDITION_KEYS)]
    return frozenset(normalize_counter_type(a or b)
                     for value in gates for a, b in COUNTER_READ.findall(value))


def conditioned_on_counters(script_text: str | None, counter_type: str) -> bool:
    """Whether a static's condition reads its ``counter_type`` counters."""
    return normalize_counter_type(counter_type) in condition_counter_types(script_text)


#: What a ``pt`` declaration's ``value`` asks for: a base set outright (layer
#: 7a or 7b, a characteristic-defining ability's or a "base power and
#: toughness" effect's), or a boost (layer 7c).
PT_VALUES = frozenset({"=", "+"})


def _carries(contribution: Contribution, field: str, value: str | None) -> bool:
    if field == "pt":
        boosts, sets = contribution.pt_boost != (0, 0), contribution.set_pt is not None
        return {None: boosts or sets, "=": sets, "+": boosts}[value]
    found = getattr(contribution, field)
    if value is None:
        return bool(found)
    if field == "keywords":
        return normalize_keyword(value) in {normalize_keyword(k) for k in found}
    # The record spells types lower-case (``creature``, ``-creature``), a
    # declaration as the rules do (``Creature``).
    return value.lower() in {f.lower() for f in found}


#: What a contribution's flat lists may name beside a type or colour: a line
#: set outright, and a whole class at once (``Contribution``'s docstring): the
#: connector's ``all-creature-types`` (a changeling's grant) and ``all-`` with
#: each of Forge's ``RemoveType`` classes, which a static removes (``-all-card-
#: types`` for ``RemoveCardTypes$``, how Forge sets a card type, 205.1a).
_LIST_TOKENS = frozenset({"=", "all-creature-types", "all-land-types", "all-artifact-types",
                          "all-enchantment-types", "all-card-types", "all-super-types",
                          "all-sub-types", "all-types"})
_COLOURS = frozenset("WUBRGC")


def _bare(value: Any) -> Any:
    """``value`` without a leading ``-`` (a removal)."""
    return value[1:] if isinstance(value, str) and value.startswith("-") else value


def _keyword_value(family: str, name: str, value: Any) -> None:
    dv.keyword(family, name, _bare(value))


def _colour_value(family: str, name: str, value: Any) -> None:
    bare = _bare(value)
    if bare not in _COLOURS and bare not in _LIST_TOKENS:
        raise ValueError(f"{family}: {name} {value!r} is no colour")


def _names_a_type_class(bare: Any) -> bool:
    """Whether ``bare`` is a list token, a card type or a supertype."""
    if not isinstance(bare, str):
        return False
    lower = bare.lower()
    return lower in _LIST_TOKENS or lower in dv.DECLARED_CARD_TYPES or lower in dv.SUPERTYPES


def _type_value(family: str, name: str, value: Any) -> None:
    bare = _bare(value)
    if not _names_a_type_class(bare):
        dv.subtype(family, name, bare)


#: The check a ``value`` of each field passes.
_VALUE_CHECKS = {"keywords": _keyword_value, "colors": _colour_value, "types": _type_value}


def _value_check(field: str):
    """The check a ``value`` of ``field`` passes; a leading ``-`` names a removal."""
    return _VALUE_CHECKS.get(field, _type_value)


@dataclass(frozen=True, slots=True)
class ContinuousContribution(EventlessFamily):
    id: str = "continuous_contribution"
    kinds: frozenset[str] = frozenset({"continuous"})
    params: frozenset[str] = frozenset(
        {"field", "value", "source_token_kind", "counter_condition", "source_keyword",
         "script_param", "affected_face_state", "designation"})
    general: frozenset[str] = frozenset({"field", "value", "source_keyword", "designation"})

    def needs(self, params: Mapping[str, Any]) -> frozenset[str]:
        needs = set()
        if "affected_face_state" in params:
            needs.add("face_state")
        if "designation" in params:
            needs.add("designations")
        return frozenset(needs)

    def validate(self, params: Mapping[str, Any]) -> None:
        field = params.get("field")
        if field not in FIELDS:
            raise ValueError(f"continuous_contribution: unknown field {field!r}")
        if field == "pt" and params.get("value", "=") not in PT_VALUES:
            raise ValueError(f"continuous_contribution: a pt value is one of {sorted(PT_VALUES)}")
        if "value" in params and field != "pt":
            _value_check(field)(self.id, "value", params["value"])
        dv.check(self.id, params, {
            "source_token_kind": dv.token_kind, "counter_condition": dv.counter_type,
            "source_keyword": dv.keyword, "script_param": dv.script_param,
            "affected_face_state": dv.face_state, "designation": dv.designation})

    def compile(self, params: Mapping[str, Any]) -> Matcher:
        return ContributionMatcher.of(params)

    def match(self, record: EffectRecord, lines: SidecarLookup | None,
              params: Mapping[str, Any]) -> FamilyMatch | None:
        return self.compile(params)(record, lines)


#: The parameters that say which statics a rule speaks for, so which records
#: its near miss is: a static's source (its token kind, a keyword its card
#: prints, its root segment's parameters, the counters its condition reads),
#: or the entities its contribution reaches (a designation, a face state).
SCOPES = frozenset({"script_param", "source_keyword", "counter_condition",
                    "source_token_kind", "designation", "affected_face_state"})


@dataclass(frozen=True, slots=True, eq=False)
class ContributionMatcher:
    """A compiled ``continuous_contribution`` declaration."""

    field: str | None
    value: str | None
    #: The static's source filters, None where absent.
    token_kind: str | None
    counter_condition: str | None
    script_param: Any
    source_keyword: str | None
    #: ``affected_face_state`` and ``designation``, None where absent.
    face: str | None
    designation: str | None
    #: The declaration carries a scoping parameter: its near miss is counted.
    scoped: bool

    @classmethod
    def of(cls, params: Mapping[str, Any]) -> ContributionMatcher:
        return cls(params.get("field"), params.get("value"),
                   params.get("source_token_kind"), params.get("counter_condition"),
                   params.get("script_param"), params.get("source_keyword"),
                   params.get("affected_face_state"), params.get("designation"),
                   bool(SCOPES & set(params)))

    def __call__(self, record: EffectRecord, lines: SidecarLookup | None) -> FamilyMatch | None:
        if record.kind is not RecordKind.CONTINUOUS or not self._source_fits(record, lines):
            return None
        contributions = self._affected(record)
        if not contributions:
            return None
        carrying, applied = self._polarities(record, contributions)
        host = source_ids(record)
        if carrying:
            return FamilyMatch(Polarity.FIRES, True, host, carrying)
        if not applied or not self.scoped:
            return None
        return FamilyMatch(Polarity.DOES_NOT_FIRE, False, host, applied)

    def _affected(self, record: EffectRecord) -> tuple[Contribution, ...]:
        """The contributions to an entity in the declared face state, all where none is."""
        contributions = record.payload.contributions
        face = self.face
        if face is None:
            return contributions
        return tuple(c for c in contributions if _entity_fact(
            record, c.entity, lambda entity: has_face_state(entity, face)))

    def _source_fits(self, record: EffectRecord, lines: SidecarLookup | None) -> bool:
        """Whether the acting static is one the declaration's source filters name."""
        if self.token_kind is not None and not source_is_token_of_kind(
                record.state, self.token_kind, record.ability):
            return False
        if not self._counters_fit(record, lines):
            return False
        if self.script_param is not None and not script_params_match(
                acting_root_params(record, lines), self.script_param):
            return False
        return self.source_keyword is None or card_has_keyword(
            record.ability or (), lines, self.source_keyword)

    def _counters_fit(self, record: EffectRecord, lines: SidecarLookup | None) -> bool:
        if self.counter_condition is None:
            return True
        line = acting_line(record, lines)
        return conditioned_on_counters(line.script_text if line else None,
                                       self.counter_condition)

    def _polarities(self, record: EffectRecord, contributions: tuple[Contribution, ...]
               ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """``(carrying, applied)``: the entities a contribution carrying the
        declared field reaches, and every entity the static applies to; under a
        ``designation``, the carriers holding it and the others lacking it."""
        carrying = tuple(dict.fromkeys(
            c.entity for c in contributions if _carries(c, self.field, self.value)))
        applied = tuple(dict.fromkeys(c.entity for c in contributions))
        designation = self.designation
        if designation is None:
            return carrying, applied

        def holds(entity_id: str) -> bool | None:
            return _entity_fact(record, entity_id,
                                lambda entity: has_designation(entity, designation))
        return (tuple(e for e in carrying if holds(e)),
                tuple(e for e in applied if e not in carrying and holds(e) is False))


def _entity_fact(record: EffectRecord, entity_id: str, read) -> bool | None:
    """``read`` of the snapshot entity ``entity_id``; None where it is not in
    the snapshot or the fact is unreadable."""
    entity = record.state.entity(entity_id)
    return None if entity is None else read(entity)


FAMILY = register(ContinuousContribution())
