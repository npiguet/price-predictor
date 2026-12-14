"""The per-entity head's loss (FR-080, FR-081, FR-082, FR-085).

A row's loss is summed over its targets, then averaged over every row of the
batch, scored or not (:func:`~effects.domain.loss_rows.per_row`): the rows are
the batch's records. The other heads' losses are in
:mod:`~effects.domain.record_head_losses` and
:mod:`~effects.domain.text_head_losses`.

Every mask is tested and indexed on the host, where it was built, and rows are
gathered by index: a device mask would stall the step until the GPU drains.
What the host picks is an :class:`EntityLossPlan`, which a training step's
worker builds ahead of the step, so the training process only gathers and
scores; any other caller has it built on the spot (:meth:`EntityLossPlan.of`).

A shipped head's loss takes ``scale``, each term's reciprocal loss denominator
(FR-062), and sums its terms scaled; its reported parts stay in nats.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as functional

from effects.domain.entity_field_targets import EntityTargetBatch
from effects.domain.field_kinds import FIELD_KINDS, FieldScoring
from effects.domain.field_types import FieldType
from effects.domain.input_layout import MAGNITUDE_CAP
from effects.domain.loss_rows import Rows, per_row, scaled
from effects.domain.output_layout import (
    DISPERSION_INDEX,
    FIELD_SLICES,
    GATE_INDEX,
    GATE_TERM,
    PER_ENTITY_TERMS,
    FieldSpec,
)


@dataclass(frozen=True, slots=True)
class LossParts:
    """The per-entity loss by term, still on the device: names beside one
    float64 tensor, read back in one synchronization."""

    names: tuple[str, ...] = ()
    values: torch.Tensor | None = None

    def __bool__(self) -> bool:
        return bool(self.names)

    def as_dict(self) -> dict[str, float]:
        if self.values is None:
            return {}
        return dict(zip(self.names, self.values.tolist()))

    def joined(self, other: LossParts) -> LossParts:
        """These parts followed by ``other``'s, one tensor still on the device."""
        if other.values is None:
            return self
        if self.values is None:
            return other
        return LossParts((*self.names, *other.names),
                         torch.cat([self.values, other.values.to(self.values.device)]))


@dataclass(frozen=True, slots=True)
class FieldGroupPlan:
    """One group of same-kind fields as the loss scores it: the flat entity
    rows any member is scored at, the members' output columns, their
    targets and weights at those rows (0 where a member is not scored), and
    their log-dispersions' indices where their type has a magnitude."""

    names: tuple[str, ...]
    type: FieldType
    arity: int
    width: int
    rows: torch.Tensor
    columns: torch.Tensor
    target: torch.Tensor
    weights: torch.Tensor
    dispersion: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class EntityLossPlan:
    """What the per-entity loss reads off one batch's targets, picked on the
    host: where the gate trains, with its targets and weights, each scored
    group of fields (:class:`FieldGroupPlan`), the scored fields' loss terms
    (:attr:`FieldSpec.term`) in the step's field order, the 0/1
    matrix summing the fields, in group order, into those terms, and every
    term's index in :data:`PER_ENTITY_TERMS`, the gate's first."""

    gate_rows: torch.Tensor
    gate_target: torch.Tensor
    gate_weights: torch.Tensor | None
    groups: tuple[FieldGroupPlan, ...]
    names: tuple[str, ...]
    term_sums: torch.Tensor
    term_index: torch.Tensor

    @classmethod
    def of(cls, targets: EntityTargetBatch, fields: tuple[FieldSpec, ...]) -> EntityLossPlan:
        """``targets``' plan under the step's ``fields``. Indices and masks
        are the host's; a target is taken wherever its values are."""
        scored = Rows.of(targets.gate_scored, torch.device("cpu")).host
        weights = targets.gate_weights()
        groups = [
            plan for group in _same_kind([
                spec for spec in fields if spec.name in targets.fields.values])
            if (plan := _group_plan(targets, group)) is not None
        ]
        term = {spec.name: spec.term for spec in fields}
        term_of = [term[name] for plan in groups for name in plan.names]
        named = set(term_of)
        names = tuple(dict.fromkeys(spec.term for spec in fields if spec.term in named))
        position = {term: index for index, term in enumerate(names)}
        term_sums = torch.zeros(len(names), len(term_of))
        term_sums[[position[term] for term in term_of], range(len(term_of))] = 1.0
        return cls(
            gate_rows=scored,
            gate_target=targets.gate.detach().cpu().flatten().index_select(0, scored).float(),
            gate_weights=(None if weights is None
                          else weights.flatten().index_select(0, scored)),
            groups=tuple(groups), names=names, term_sums=term_sums,
            term_index=torch.tensor([_PER_ENTITY_TERM_INDEX[name]
                                     for name in (GATE_TERM, *names)]),
        )

    def to(self, device, *, non_blocking: bool = False) -> EntityLossPlan:
        """The plan with every tensor on ``device``."""
        return _moved(self, lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pinned(self) -> EntityLossPlan:
        """The plan in page-locked host memory, for a ``non_blocking`` :meth:`to`."""
        return _moved(self, lambda tensor: tensor.pin_memory())


def _moved(value, move):
    """``value``, a plan or a group plan, with ``move`` applied to every tensor in it."""
    changed = {}
    for spec in fields(value):
        item = getattr(value, spec.name)
        if isinstance(item, torch.Tensor):
            changed[spec.name] = move(item)
        elif spec.name == "groups":
            changed[spec.name] = tuple(_moved(group, move) for group in item)
    return replace(value, **changed)


@dataclass(frozen=True, slots=True)
class EntityLossScoring:
    """How the per-entity head is scored: the ``fields`` active at the step,
    the head's log-dispersions in :data:`DISPERSED_FIELDS` order (which a
    count or signed-delta field needs), each term's reciprocal loss
    denominator in :data:`PER_ENTITY_TERMS` order (FR-062; None scores every
    term unscaled), whether the terms are reported, and the batch's
    :class:`EntityLossPlan` when it was built ahead (None builds it)."""

    fields: tuple[FieldSpec, ...]
    log_dispersion: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    report_parts: bool = False
    plan: EntityLossPlan | None = None


def magnitude_target(spec: FieldSpec, target: torch.Tensor) -> torch.Tensor:
    """The magnitude a count or signed-delta field's count term trains on,
    at the per-entity head's cap, so anything scoring that term reads the
    target the same way."""
    return FIELD_KINDS[spec.type].magnitude(target, cap=MAGNITUDE_CAP)


def field_loss(
    spec: FieldSpec, prediction: torch.Tensor, target: torch.Tensor,
    *, log_dispersion: torch.Tensor | None = None,
) -> torch.Tensor:
    """The loss for one field, chosen by what the field is (FR-080), every
    magnitude scored at :data:`MAGNITUDE_CAP`; ``log_dispersion`` is the
    field's own, which a count or signed delta needs."""
    return FIELD_KINDS[spec.type].loss(
        prediction, target, FieldScoring(spec.arity, MAGNITUDE_CAP, log_dispersion),
    )


def per_entity_loss(
    outputs: torch.Tensor, targets: EntityTargetBatch, scoring: EntityLossScoring,
) -> tuple[torch.Tensor, LossParts]:
    """The per-entity head's loss, per record, and its terms when
    ``scoring.report_parts``.

    Args:
        outputs: ``(batch, entities, PER_ENTITY_WIDTH)``, already gathered
            column for column with ``targets``.
        scoring: the fields active at this step, the head's log-dispersions
            and each term's reciprocal loss denominator (:class:`EntityLossScoring`).

    The gate trains wherever :attr:`~EntityTargetBatch.gate_scored` puts it,
    a field wherever :meth:`~EntityTargetBatch.scored` does: what
    ``scoring.plan`` picked, or :meth:`EntityLossPlan.of` picks here. The
    parts are each term's loss in nats per record, before any scaling, so
    they compare with a constant predictor's; the loss is their scaled sum.
    """
    plan = scoring.plan if scoring.plan is not None else EntityLossPlan.of(targets, scoring.fields)
    plan = plan.to(outputs.device, non_blocking=True)
    flat_outputs = outputs.reshape(-1, outputs.shape[-1])
    gate = _gate_term(flat_outputs, plan)
    names, sums = plan.names, _field_sums(flat_outputs, plan, scoring.log_dispersion)
    terms = torch.cat([gate.reshape(1), sums])
    total = scaled(terms, None if scoring.scale is None
                   else scoring.scale.index_select(0, plan.term_index))

    records = int(outputs.shape[0])
    parts = LossParts()
    if scoring.report_parts:
        parts = LossParts((GATE_TERM, *names), terms.detach().double() / max(records, 1))
    return per_row(total, records), parts


_PER_ENTITY_TERM_INDEX: dict[str, int] = {name: i for i, name in enumerate(PER_ENTITY_TERMS)}


def _gate_term(flat_outputs: torch.Tensor, plan: EntityLossPlan) -> torch.Tensor:
    """The affected gate's BCE over every real entity of a record that trains
    it, summed (a playability record trains none, root spec § 11.4), each
    entity at its rule-mask weight (FR-061): under the hard mask an added
    copy trains the gate on its drawn rule's entities alone."""
    if plan.gate_rows.numel() == 0:
        return flat_outputs.new_zeros((), dtype=torch.float32)
    return functional.binary_cross_entropy_with_logits(
        flat_outputs.index_select(0, plan.gate_rows)[:, GATE_INDEX].float(),
        plan.gate_target,
        weight=plan.gate_weights,
        reduction="sum",
    )


def _same_kind(fields) -> list[list[FieldSpec]]:
    """``fields`` grouped by type and width, each group in field order: one
    group's terms are computed in one call."""
    groups: dict[tuple[FieldType, int], list[FieldSpec]] = {}
    for spec in fields:
        groups.setdefault((spec.type, spec.arity), []).append(spec)
    return list(groups.values())


def _field_sums(
    flat_outputs: torch.Tensor, plan: EntityLossPlan, log_dispersion: torch.Tensor | None,
) -> torch.Tensor:
    """Each scored term's loss, its fields' losses summed over the entities
    each is scored at, as one vector in ``plan.names`` order.

    Fields of one type and width are scored together, over every entity any
    of them is scored at, each weighted 1 where it is scored and 0 elsewhere:
    the sums the field-by-field loop takes, at one call per group. A field
    the rule mask weighs (FR-061) takes its weight where it is scored. The
    fields' sums reach their terms through ``plan.term_sums``: a product
    summed in float32, outside autocast's reach, in an order that does not
    vary from run to run as an ``index_add`` on the GPU would.
    """
    if not plan.groups:
        return flat_outputs.new_zeros(0, dtype=torch.float32)
    stacked = torch.cat([_group_sums(flat_outputs, group, log_dispersion)
                         for group in plan.groups])
    return (plan.term_sums * stacked).sum(1)


def _group_sums(
    flat_outputs: torch.Tensor, group: FieldGroupPlan, log_dispersion: torch.Tensor | None,
) -> torch.Tensor:
    """One same-kind group's per-field sums."""
    predicted = flat_outputs.index_select(0, group.rows).index_select(1, group.columns).reshape(
        -1, len(group.names), group.width,
    )
    dispersion = None
    if group.dispersion is not None:
        if log_dispersion is None:
            raise ValueError(
                f"{group.names[0]} is scored by a negative binomial and needs the "
                "per-entity head's log-dispersions"
            )
        dispersion = log_dispersion.index_select(0, group.dispersion)
    terms = FIELD_KINDS[group.type].terms(
        predicted.float(), group.target, FieldScoring(group.arity, MAGNITUDE_CAP, dispersion),
    )
    return (terms * group.weights).sum(0)


def _group_plan(targets: EntityTargetBatch, group: list[FieldSpec]) -> FieldGroupPlan | None:
    """One same-kind group's plan; None where it scores nothing."""
    kept = _scored_members(targets, group)
    if kept is None:
        return None
    group, masks = kept
    rows = Rows.of(masks.any(1), torch.device("cpu"))
    first = group[0]
    return FieldGroupPlan(
        names=tuple(spec.name for spec in group), type=first.type, arity=first.arity,
        width=first.width, rows=rows.host,
        columns=torch.cat([torch.arange(*FIELD_SLICES[spec.name]) for spec in group]),
        target=_group_target(targets, rows.host, group, masks.shape[0]),
        weights=rows.select(_weighed(masks, targets, group)).to(torch.float32),
        dispersion=(torch.tensor([DISPERSION_INDEX[spec.name] for spec in group])
                    if first.type.has_magnitude else None),
    )


def _scored_members(
    targets: EntityTargetBatch, group: list[FieldSpec],
) -> tuple[list[FieldSpec], torch.Tensor] | None:
    """The members of ``group`` scored anywhere, beside their ``(entities,
    members)`` masks; None where none is."""
    masks = torch.stack([targets.scored(spec.name).reshape(-1) for spec in group], dim=1)
    scored = masks.any(0)
    if not scored.any():
        return None
    if scored.all():
        return group, masks
    keep = scored.nonzero().squeeze(1)
    return [group[int(i)] for i in keep], masks.index_select(1, keep)


def _weighed(
    masks: torch.Tensor, targets: EntityTargetBatch, group: list[FieldSpec],
) -> torch.Tensor:
    """``masks`` as each member's weight where scored: the rule mask's (FR-061)
    for a field it weighs, 1 for the others; the masks as they are where none
    is weighed."""
    weighed = [targets.field_weights(spec.name) for spec in group]
    if all(weight is None for weight in weighed):
        return masks
    return masks.float() * torch.stack([
        torch.ones(masks.shape[0]) if weight is None else weight.reshape(-1)
        for weight in weighed
    ], dim=1)


def _group_target(
    targets: EntityTargetBatch, rows: torch.Tensor, group: list[FieldSpec], entities: int,
) -> torch.Tensor:
    """``(rows, members[, arity])``: the group's targets at the host ``rows``,
    taken wherever the targets are."""
    first = group[0]
    member = (first.arity,) if first.type.per_member else ()
    target = torch.stack([
        targets.fields.values[spec.name].reshape(entities, *member)
        for spec in group
    ], dim=1)
    return target.index_select(0, rows.to(target.device, non_blocking=True))


