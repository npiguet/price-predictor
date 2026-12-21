"""The rule mask (FR-061, research T1): how much one copy of a curated record
trains each output.

Rule budgets add copies of a record for one rule (FR-054). Unmasked, an added
copy repeats every other output the record carries and distorts them; the
mask decides, per copy, which outputs train and at what weight, from the
copy's ``curation`` and each rule's effective outputs, those of the outputs
the manifest's rule map names per rule that its tagged records carry
(FR-060a, ``rule_output_carriage``).

``hard`` (the default): an added copy trains the outputs of every rule its
record was drawn for, and the affected output only on its drawn rule's tag
entities, both roles (research R1: the condition entities its condition
reads and the outcome entities its outcome falls on); every other output is
masked. ``soft``: every copy trains every output,
outputs other than the drawn rules' weighing ``natural_share / copies``.
Under ``hard`` a natural copy trains everything at full weight; under ``soft``
it weighs as any copy does, a record no copy was drawn for at one (n = d). A
record aimed at a rule (a directed fork's, or one collected by
``collect-coverage`` or ``collect-altered-cards``, ``aimed_at`` set whatever its
value) is a record like any other here: its natural copy follows n / d, its
added copies are masked. A record with no ``curation`` (a lethality
copy, a record no build curated) trains at full weight.

A reader that weighs a validation row (the explained-deviance sample, the
freeze's standard errors) reads a copy :func:`weighed_by_class`: its weights
scaled by its ``curation.class_weight``, the weight that gives a validation
stratum the training stratum's class mix (FR-059a). Training and every reader
taking each record once read :func:`copy_weights` alone.

An output is named as the map names it: a per-entity field, a verdict or
global field, ``created_objects`` for the whole created-objects head, or
``affected`` for the affected output. A per-class reading (``mana_delta_g``,
``counters_delta_p1p1``) weighs the three fields of the ladder it is read off
(``output_layout.output_fields``). The training-only value, script-API and MLM
heads read encoded texts, not records, and no mask reaches them.

Torch-free, so the surface collation and the heads' targets read one answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from effects.domain.output_layout import output_fields

#: The affected output, as the rule map names it.
AFFECTED_OUTPUT = "affected"
#: The created-objects head, which the map names whole.
CREATED_OBJECTS_OUTPUT = "created_objects"


class RuleMask(StrEnum):
    """``--rule-mask``: how an added copy trains the outputs its rule does not
    name (FR-061)."""

    HARD = "hard"
    SOFT = "soft"


@dataclass(frozen=True, slots=True)
class CopyWeights:
    """One copy's weight on each output.

    ``full`` names the outputs that train at weight one, ``elsewhere`` is
    every other output's weight. ``affected_entities``, when set, are the only
    entities the affected output trains on, at weight one; None trains it
    on every entity at its output weight. ``scale`` multiplies every weight:
    a validation row's class weight where a reader weighs rows
    (:func:`weighed_by_class`), one everywhere else.
    """

    elsewhere: float = 1.0
    full: frozenset[str] = frozenset()
    affected_entities: frozenset[str] | None = None
    scale: float = 1.0

    def weight(self, output: str) -> float:
        """The weight of ``output`` on this copy."""
        return self.scale * (1.0 if output in self.full else self.elsewhere)

    def affected_weight(self, subject: str | None) -> float:
        """The affected output's weight at one entity of this copy."""
        if self.affected_entities is None:
            return self.weight(AFFECTED_OUTPUT)
        return self.scale if subject in self.affected_entities else 0.0

    @property
    def unmasked(self) -> bool:
        """Whether every output trains at weight one."""
        return self.elsewhere == 1.0 and self.affected_entities is None and self.scale == 1.0


#: A copy every output trains at full weight.
FULL_WEIGHT = CopyWeights()


def copy_weights(
    record, mode: RuleMask | None, rule_outputs: Mapping[str, tuple[str, ...]],
) -> CopyWeights:
    """How ``record``'s copy trains each output under ``mode`` (FR-061);
    None trains every record at full weight, as evaluation reads them.

    ``rule_outputs`` is the manifest's ``rule -> effective outputs``
    (FR-060a). An added copy whose drawn rule names no output the record
    carries trains nothing but the affected output on its rule's entities, since a
    masked-in output with no target trains nothing; one whose rule names no
    entity in either role does not train the affected output.
    """
    curation = getattr(record, "curation", None)
    if mode is None or curation is None:
        return FULL_WEIGHT
    full = _drawn_fields(curation, rule_outputs)
    if RuleMask(mode) is RuleMask.HARD:
        if not curation.is_added:
            return FULL_WEIGHT
        return CopyWeights(0.0, full, frozenset(curation.rule_entities))
    share = min(curation.natural_share / max(curation.copies, 1), 1.0)
    if share == 1.0:
        return FULL_WEIGHT
    return CopyWeights(share, full)


def _drawn_fields(curation, rule_outputs: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
    """The fields the effective outputs of ``curation``'s drawn rules name.

    A per-colour mana reading the map names trains the ladder it reads.
    """
    return frozenset(
        field for rule in curation.drawn_rules for output in rule_outputs.get(rule, ())
        for field in output_fields(output)
    )


def weighed_by_class(weights: CopyWeights, record) -> CopyWeights:
    """``weights`` scaled by ``record``'s ``curation.class_weight`` (FR-059a):
    how a reader weighing validation rows reads a copy. A record with no
    ``curation`` weighs one."""
    curation = getattr(record, "curation", None)
    scale = 1.0 if curation is None else float(curation.class_weight)
    return weights if scale == 1.0 else replace(weights, scale=weights.scale * scale)
