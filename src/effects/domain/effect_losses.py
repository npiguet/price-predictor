"""The per-entity head's loss (FR-080, FR-081, FR-082, FR-085).

A row's loss is summed over its targets, then averaged over every row of the
batch, scored or not (:func:`~effects.domain.loss_rows.per_row`): the rows are
the batch's records. The other heads' losses are in
:mod:`~effects.domain.record_head_losses` and
:mod:`~effects.domain.text_head_losses`.

The loss masks rather than selects: every field of the step is scored at
every entity of the batch, and an entity a field does not train at is scored
on a stand-in target of 0 and dropped with ``where``, so its term is finite
and its zero weight never makes a NaN gradient. The loss therefore has one
structure per field set, which compiles on the GPU
(:func:`~effects.domain.loss_rows.compiled_on_gpu`). Where each field trains
is decided on the host, where the masks were built, into an
:class:`EntityLossPlan`, which a training step's worker builds ahead of the
step; any other caller has it built on the spot (:meth:`EntityLossPlan.of`).

A shipped head's loss takes ``scale``, each term's reciprocal loss denominator
(FR-062), and sums its terms scaled; its reported parts stay in nats.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as functional

from effects.domain.entity_field_targets import EntityTargetBatch
from effects.domain.field_kinds import FIELD_KINDS, FieldScoring
from effects.domain.field_types import FieldType
from effects.domain.input_layout import MAGNITUDE_CAP
from effects.domain.loss_rows import compiled_on_gpu, per_row, scaled
from effects.domain.output_layout import (
    AFFECTED_INDEX,
    AFFECTED_TERM,
    DISPERSION_INDEX,
    FIELD_SLICES,
    FIELDS_BY_NAME,
    PER_ENTITY_TERMS,
    FieldSpec,
)

#: The bound a plan clamps its targets to before storing them as ``int8``.
#: Every target is a whole number, and above :data:`MAGNITUDE_CAP` the loss
#: reads no difference (a magnitude is capped, a direction is a sign).
TARGET_BOUND = 127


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
class EntityGroupLayout:
    """One group of same-kind fields as the loss scores them in one call:
    their names, type, arity and per-member output width, their output
    columns, their targets' span of the plan's ``target`` columns, their span
    of its per-field columns, and their log-dispersions' indices where their
    type has a magnitude."""

    names: tuple[str, ...]
    type: FieldType
    arity: int
    width: int
    columns: tuple[int, ...]
    target: tuple[int, int]
    members: tuple[int, int]
    dispersion: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class EntityLossLayout:
    """How a field set is scored: its fields grouped by type and width, each
    group's targets and fields side by side in group order, the permutation
    from group order to the step's field order (None when they agree) and
    every term's index in :data:`PER_ENTITY_TERMS`, the affected output's first."""

    names: tuple[str, ...]
    groups: tuple[EntityGroupLayout, ...]
    order: tuple[int, ...] | None
    term_index: tuple[int, ...]
    target_width: int

    @property
    def grouped_names(self) -> tuple[str, ...]:
        """The fields in group order: the plan's per-field columns."""
        return tuple(name for group in self.groups for name in group.names)


@functools.cache
def entity_loss_layout(names: tuple[str, ...]) -> EntityLossLayout:
    """The layout of the field set ``names``, in the step's field order;
    built once per field set."""
    groups: list[EntityGroupLayout] = []
    target = members = 0
    for specs in _same_kind([FIELDS_BY_NAME[name] for name in names]):
        group = _group_layout(specs, target, members)
        groups.append(group)
        target, members = group.target[1], group.members[1]
    return EntityLossLayout(
        names=names, groups=tuple(groups), order=_field_order(names, groups),
        term_index=tuple(_PER_ENTITY_TERM_INDEX[name] for name in (AFFECTED_TERM, *names)),
        target_width=target,
    )


def _group_layout(specs: list[FieldSpec], target: int, members: int) -> EntityGroupLayout:
    """The same-kind fields ``specs``' group, its targets from column
    ``target`` and its fields from column ``members`` of the plan's on."""
    first = specs[0]
    per_target = first.arity if first.type.per_member else 1
    return EntityGroupLayout(
        names=tuple(spec.name for spec in specs), type=first.type, arity=first.arity,
        width=first.width,
        columns=tuple(column for spec in specs for column in range(*FIELD_SLICES[spec.name])),
        target=(target, target + per_target * len(specs)),
        members=(members, members + len(specs)),
        dispersion=_dispersion_indices(specs) if first.type.has_magnitude else None,
    )


def _dispersion_indices(specs: list[FieldSpec]) -> tuple[int, ...]:
    return tuple(DISPERSION_INDEX[spec.name] for spec in specs)


def _field_order(
    names: tuple[str, ...], groups: list[EntityGroupLayout],
) -> tuple[int, ...] | None:
    """The permutation from group order to the field order ``names``; None
    when they agree."""
    grouped = [name for group in groups for name in group.names]
    position = {name: index for index, name in enumerate(grouped)}
    order = tuple(position[name] for name in names)
    return None if order == tuple(range(len(names))) else order


@dataclass(frozen=True, slots=True)
class EntityLossPlan:
    """What the per-entity loss reads off one batch's targets, decided on the
    host, every tensor with one row per entity of the batch (``batch *
    entities`` rows): the affected output's target and its weight (zero where
    it does not train), every field's targets in group order (:class:`EntityLossLayout`,
    ``int8``), where each field trains, each record's rule-mask weight on
    each field (``(batch, fields)``, one where it weighs nothing), and the
    terms reported: the affected output and every field trained anywhere in the batch,
    by name and by index into the loss's terms."""

    names: tuple[str, ...]
    affected_target: torch.Tensor
    affected_weight: torch.Tensor
    target: torch.Tensor
    scored: torch.Tensor
    field_weight: torch.Tensor
    reported: tuple[str, ...]
    reported_index: torch.Tensor

    @property
    def layout(self) -> EntityLossLayout:
        return entity_loss_layout(self.names)

    @classmethod
    def of(cls, targets: EntityTargetBatch, fields: tuple[FieldSpec, ...]) -> EntityLossPlan:
        """``targets``' plan under the step's ``fields``: every one of them
        the targets carry is scored, at the entities
        :meth:`~EntityTargetBatch.scored` names."""
        names = tuple(spec.name for spec in fields if spec.name in targets.fields.values)
        grouped = entity_loss_layout(names).grouped_names
        records, entities = targets.mask.shape
        rows = records * entities
        scored = _scored_columns(targets, grouped, rows)
        reported = (AFFECTED_TERM, *_trained_fields(names, grouped, scored))
        term = {name: index for index, name in enumerate((AFFECTED_TERM, *names))}
        return cls(
            names=names,
            affected_target=targets.affected_target.detach().cpu().reshape(rows).float(),
            affected_weight=_affected_weight(targets, rows),
            target=_target_columns(targets, grouped, rows).clamp(
                -TARGET_BOUND, TARGET_BOUND).to(torch.int8),
            scored=scored,
            field_weight=_field_weights(targets, grouped, records),
            reported=reported,
            reported_index=torch.tensor([term[name] for name in reported]),
        )

    def to(self, device, *, non_blocking: bool = False) -> EntityLossPlan:
        """The plan with every tensor on ``device``."""
        return _moved(self, lambda tensor: tensor.to(device, non_blocking=non_blocking))

    def pinned(self) -> EntityLossPlan:
        """The plan in page-locked host memory, for a ``non_blocking`` :meth:`to`."""
        return _moved(self, lambda tensor: tensor.pin_memory())


def _target_columns(
    targets: EntityTargetBatch, grouped: tuple[str, ...], rows: int,
) -> torch.Tensor:
    """Every field's targets in group order, ``(rows, target width)``."""
    if not grouped:
        return torch.zeros(rows, 0)
    values = targets.fields.values
    return torch.cat([values[name].detach().cpu().reshape(rows, -1) for name in grouped], dim=1)


def _scored_columns(
    targets: EntityTargetBatch, grouped: tuple[str, ...], rows: int,
) -> torch.Tensor:
    """Where each field trains, ``(rows, fields)`` in group order."""
    if not grouped:
        return torch.zeros(rows, 0, dtype=torch.bool)
    return torch.stack([targets.scored(name).reshape(rows) for name in grouped], dim=1)


def _field_weights(
    targets: EntityTargetBatch, grouped: tuple[str, ...], records: int,
) -> torch.Tensor:
    """Each record's rule-mask weight on each field, ``(records, fields)``
    in group order; one for a field the targets weigh nothing."""
    field_weight = torch.ones(records, len(grouped))
    for column, name in enumerate(grouped):
        weight = targets.fields.weights.get(name)
        if weight is not None:
            field_weight[:, column] = weight.detach().cpu().float()
    return field_weight


def _trained_fields(
    names: tuple[str, ...], grouped: tuple[str, ...], scored: torch.Tensor,
) -> list[str]:
    """The fields of ``names`` trained anywhere in the batch, in field order."""
    trained = scored.any(0)
    position = {name: column for column, name in enumerate(grouped)}
    return [name for name in names if bool(trained[position[name]])]


def _affected_weight(targets: EntityTargetBatch, rows: int) -> torch.Tensor:
    """The affected output's weight at each entity: zero where it does not
    train, else its rule-mask weight."""
    affected_weight = targets.affected_scored.reshape(rows).float()
    weights = targets.affected_weights()
    if weights is not None:
        affected_weight = affected_weight * weights.reshape(rows)
    return affected_weight


def _moved(plan: EntityLossPlan, move) -> EntityLossPlan:
    """``plan`` with ``move`` applied to every tensor in it."""
    return replace(plan, **{
        spec.name: move(getattr(plan, spec.name)) for spec in fields(plan)
        if isinstance(getattr(plan, spec.name), torch.Tensor)
    })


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

    The affected output trains wherever
    :attr:`~EntityTargetBatch.affected_scored` puts it, a field wherever
    :meth:`~EntityTargetBatch.scored` does: what ``scoring.plan`` decided, or
    :meth:`EntityLossPlan.of` decides here. The parts are the affected
    output's and each field's trained anywhere in the batch, in nats per
    record, before any scaling, so they compare with a constant
    predictor's; the loss is the scaled sum of every term.
    """
    plan = scoring.plan if scoring.plan is not None else EntityLossPlan.of(targets, scoring.fields)
    layout = plan.layout
    if scoring.log_dispersion is None and any(group.dispersion is not None
                                              for group in layout.groups):
        first = next(group for group in layout.groups if group.dispersion is not None)
        raise ValueError(
            f"{first.names[0]} is scored by a negative binomial and needs the "
            "per-entity head's log-dispersions"
        )
    device = outputs.device
    plan = plan.to(device, non_blocking=True)
    indices = _device_layout(plan.names, device)
    scale = (None if scoring.scale is None
             else scoring.scale.index_select(0, indices.term_index))
    terms = _entity_terms(
        outputs.reshape(-1, outputs.shape[-1]),
        _PlanTensors(plan.affected_target, plan.affected_weight, plan.target, plan.scored,
                     plan.field_weight),
        scoring.log_dispersion, indices,
    )
    total = scaled(terms, scale)
    records = int(outputs.shape[0])
    parts = LossParts()
    if scoring.report_parts:
        parts = LossParts(plan.reported, terms.detach().double().index_select(
            0, plan.reported_index) / max(records, 1))
    return per_row(total, records), parts


_PER_ENTITY_TERM_INDEX: dict[str, int] = {name: i for i, name in enumerate(PER_ENTITY_TERMS)}


def _same_kind(specs) -> list[list[FieldSpec]]:
    """``specs`` grouped by type and width, each group in field order: one
    group's terms are computed in one call."""
    groups: dict[tuple[FieldType, int], list[FieldSpec]] = {}
    for spec in specs:
        groups.setdefault((spec.type, spec.arity), []).append(spec)
    return list(groups.values())


@dataclass(frozen=True)
class _DeviceGroup:
    """One group's layout with its index lists as tensors on one device."""

    type: FieldType
    arity: int
    width: int
    count: int
    per_target: int
    columns: torch.Tensor
    target: tuple[int, int]
    members: tuple[int, int]
    dispersion: torch.Tensor | None

    def sums(
        self, flat_outputs: torch.Tensor, plan: _PlanTensors, weights: torch.Tensor,
        log_dispersion: torch.Tensor | None,
    ) -> torch.Tensor:
        """This same-kind group's per-field sums over every entity."""
        rows = flat_outputs.shape[0]
        predicted = flat_outputs.index_select(1, self.columns).float().reshape(
            rows, self.count, self.width)
        trains = plan.scored[:, self.members[0]:self.members[1]]
        member = (self.per_target,) if self.type.per_member else ()
        wanted = plan.target[:, self.target[0]:self.target[1]].reshape(rows, self.count, *member)
        stated = trains.reshape(rows, self.count, *([1] * len(member)))
        wanted = torch.where(stated, wanted, 0).float()
        dispersion = (None if self.dispersion is None
                      else log_dispersion.index_select(0, self.dispersion))
        terms = FIELD_KINDS[self.type].terms(
            predicted, wanted, FieldScoring(self.arity, MAGNITUDE_CAP, dispersion),
        )
        weight = weights[:, self.members[0]:self.members[1]]
        return torch.where(trains, terms * weight, 0).sum(0)


@dataclass(frozen=True)
class _DeviceLayout:
    """A field set's layout on one device: what the compiled loss reads."""

    groups: tuple[_DeviceGroup, ...]
    order: torch.Tensor | None
    term_index: torch.Tensor


@functools.cache
def _device_layout(names: tuple[str, ...], device: torch.device) -> _DeviceLayout:
    """``entity_loss_layout(names)`` on ``device``, built once per field set
    and device, so the compiled loss is handed the same object every step."""
    layout = entity_loss_layout(names)

    def on_device(values) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.long).to(device)

    return _DeviceLayout(
        groups=tuple(
            _DeviceGroup(
                type=group.type, arity=group.arity, width=group.width,
                count=len(group.names),
                per_target=(group.target[1] - group.target[0]) // len(group.names),
                columns=on_device(group.columns), target=group.target,
                members=group.members,
                dispersion=(None if group.dispersion is None
                            else on_device(group.dispersion)),
            )
            for group in layout.groups
        ),
        order=None if layout.order is None else on_device(layout.order),
        term_index=on_device(layout.term_index),
    )


@dataclass(frozen=True)
class _PlanTensors:
    """A plan's tensors on the device, as the compiled loss reads them."""

    affected_target: torch.Tensor
    affected_weight: torch.Tensor
    target: torch.Tensor
    scored: torch.Tensor
    field_weight: torch.Tensor


@compiled_on_gpu
def _entity_terms(
    flat_outputs: torch.Tensor, plan: _PlanTensors, log_dispersion: torch.Tensor | None,
    layout: _DeviceLayout,
) -> torch.Tensor:
    """Every term of the per-entity loss summed over the batch, the
    affected output's first, then each field's in the step's field order.

    The affected output's term is its BCE over every entity of a record that
    trains it (a playability record trains none, root spec § 11.4), each at
    its rule-mask weight (FR-061). A field is scored at every entity, each
    weighted by the record's rule-mask weight where it trains and 0
    elsewhere, a group of same-kind fields in one call.
    """
    affected = functional.binary_cross_entropy_with_logits(
        flat_outputs[:, AFFECTED_INDEX].float(), plan.affected_target, reduction="none",
    )
    trains_affected = plan.affected_weight != 0
    sums = [torch.where(trains_affected, affected * plan.affected_weight, 0).sum().reshape(1)]
    rows = flat_outputs.shape[0]
    records = plan.field_weight.shape[0]
    weights = torch.where(
        plan.scored,
        plan.field_weight.unsqueeze(1).expand(records, rows // records, -1).reshape(rows, -1),
        0,
    )
    for group in layout.groups:
        sums.append(group.sums(flat_outputs, plan, weights, log_dispersion))
    by_group = torch.cat(sums[1:]) if len(sums) > 1 else sums[0].new_zeros(0)
    by_field = by_group if layout.order is None else by_group.index_select(0, layout.order)
    return torch.cat([sums[0], by_field])
