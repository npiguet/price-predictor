"""The per-record heads' losses: the verdict, global and created-objects heads
(FR-078, FR-079).

A per-record head's loss by field or term is summed over the records that set
it; its loss is those terms scaled by their loss denominators (FR-062) and
summed, per record of the batch. A floating mask carries the rule mask's weight
on each field (FR-061).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as functional

from effects.domain.field_kinds import FIELD_KINDS, FieldScoring, counted, negative_binomial
from effects.domain.head_targets import HeadTargetParts
from effects.domain.input_layout import MAGNITUDE_CAP
from effects.domain.loss_rows import compiled_on_gpu, per_row, scaled
from effects.domain.output_layout import (
    CREATED_BINARIES,
    CREATED_MAGNITUDES,
    CREATED_OBJECT_SLOTS,
    CREATED_SLOT_WIDTH,
    CREATED_SPLITS,
    CREATED_TERM_COLUMNS,
    GLOBAL_LAYOUT,
    VERDICT_LAYOUT,
    CreatedSlot,
    RecordHeadLayout,
)


@dataclass(frozen=True, slots=True)
class HeadScoring:
    """How a head's terms are read: its learned ``log_dispersion`` and, for
    a loss, each term's reciprocal loss denominator ``scale`` (FR-062); None
    leaves the terms unscaled."""

    log_dispersion: torch.Tensor | None = None
    scale: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class RecordHeadTargets(HeadTargetParts):
    """A per-record head's targets: ``target`` ``(batch, layout.target_width)``,
    a categorical's column a class index, and ``mask`` ``(batch, fields)``, or
    ``(batch,)`` for a record that sets every field; a floating ``mask`` is
    each record's weight on the field under the rule mask (FR-061), zero
    where the record does not set it."""

    ON_DEVICE: ClassVar[tuple[str, ...]] = ("target",)

    target: torch.Tensor
    mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class CreatedTargets(HeadTargetParts):
    """The created-objects head's targets: ``mask`` selects the records that
    supervise the head, ``known`` ``(records, width)`` the columns each
    record says, a column it leaves unsaid (a token's controller) training
    nothing."""

    ON_DEVICE: ClassVar[tuple[str, ...]] = ("target", "known")

    target: torch.Tensor
    mask: torch.Tensor | None = None
    known: torch.Tensor | None = None


def created_objects_terms(
    prediction: torch.Tensor, targets: CreatedTargets, scoring: HeadScoring,
) -> torch.Tensor:
    """The created-objects head's loss by term, summed over records, in
    :data:`CREATED_TERMS` order: each slot term over its columns and every
    slot (:data:`CREATED_TERM_COLUMNS`), then the overflow flag.

    The K slots are in canonical order (FR-078), so no assignment problem
    arises. ``targets.mask`` selects the records that supervise the head;
    ``targets.known`` the columns each record says. ``scoring.log_dispersion``
    is the head's, in :data:`CREATED_DISPERSED` order, shared by the slots.
    """
    if scoring.log_dispersion is None:
        raise ValueError(
            "the created-objects head scores its counts by a negative binomial "
            "and needs its log-dispersions"
        )
    supervised = (None if targets.mask is None
                  else targets.mask.to(prediction.device, non_blocking=True) != 0)
    return _created_sums(
        prediction,
        _CreatedInputs(targets.target.to(prediction.device, non_blocking=True),
                       targets.known, supervised),
        scoring.log_dispersion,
    )


@dataclass(frozen=True)
class _CreatedInputs:
    """The created-objects head's targets as its loss reads them: ``target``,
    the columns each record says (``known``, None for all) and the records
    that supervise the head (``supervised``, None for all)."""

    target: torch.Tensor
    known: torch.Tensor | None
    supervised: torch.Tensor | None = None


@compiled_on_gpu
def _created_sums(
    prediction: torch.Tensor, inputs: _CreatedInputs, log_dispersion: torch.Tensor,
) -> torch.Tensor:
    """:func:`created_objects_terms` once its targets are on the device."""
    elementwise, overflow = _created_elementwise(prediction, inputs, log_dispersion)
    return torch.cat([_by_term(elementwise.sum(0)), overflow.sum().reshape(1)])


def created_objects_row_terms(
    prediction: torch.Tensor, target: torch.Tensor, known: torch.Tensor | None = None,
    *, log_dispersion: torch.Tensor,
) -> torch.Tensor:
    """:func:`created_objects_terms` before the sum over records: ``(records,
    len(CREATED_TERMS))``, each slot term summed over its columns and the
    slots, every record scored (the deviance sample's per-record losses,
    research E4)."""
    elementwise, overflow = _created_elementwise(
        prediction, _CreatedInputs(target, known), log_dispersion)
    return torch.cat([_by_term(elementwise), overflow.reshape(-1, 1)], dim=-1)


def _by_term(elementwise: torch.Tensor) -> torch.Tensor:
    """``(..., slots, slot width)`` column losses as ``(..., slot terms)``:
    each term's columns summed over every slot."""
    columns = elementwise.sum(-2)
    return torch.stack(
        [columns[..., span].sum(-1) for span in CREATED_TERM_COLUMNS.values()], dim=-1,
    )


def _created_elementwise(
    prediction: torch.Tensor, inputs: _CreatedInputs, log_dispersion: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each slot column's loss ``(records, slots, slot width)`` and the
    overflow flag's ``(records,)``, each at the weight ``inputs.known`` gives
    it, and zero on a record ``inputs.supervised`` leaves out (scored on a
    stand-in target of 0, so its term stays finite)."""
    prediction = prediction.float()
    target = inputs.target.to(prediction.device).float()
    known, supervised = inputs.known, inputs.supervised
    weights = (
        torch.ones_like(target) if known is None
        else known.to(prediction.device, non_blocking=True).to(target.dtype)
    )
    if supervised is not None:
        target = torch.where(supervised.unsqueeze(-1), target, 0)
        weights = weights * supervised.unsqueeze(-1)
    # Every slot at once, as ``(records, slots, slot width)``.
    slots = (-1, CREATED_OBJECT_SLOTS, CREATED_SLOT_WIDTH)
    predicted = prediction[:, :-1].reshape(slots)
    wanted = target[:, :-1].reshape(slots)
    weight = weights[:, :-1].reshape(slots)
    flags = slice(CreatedSlot.PRESENT, CreatedSlot.COUNT)
    elementwise = torch.cat([
        functional.binary_cross_entropy_with_logits(
            predicted[..., flags], wanted[..., flags], reduction="none",
        ),
        negative_binomial(
            predicted[..., CREATED_MAGNITUDES],
            counted(wanted[..., CREATED_MAGNITUDES], MAGNITUDE_CAP),
            log_dispersion,
        ),
        functional.binary_cross_entropy_with_logits(
            predicted[..., CREATED_BINARIES], wanted[..., CREATED_BINARIES], reduction="none",
        ),
        # A split's loss spread over its columns, ``-count · log share``
        # each: the term sums them back to the list's ``-Σ count · log share``.
        *(-wanted[..., span] * functional.log_softmax(predicted[..., span], dim=-1)
          for span in CREATED_SPLITS),
    ], dim=-1)
    overflow = functional.binary_cross_entropy_with_logits(
        prediction[:, -1], target[:, -1], reduction="none",
    ) * weights[:, -1]
    return elementwise * weight, overflow


def created_objects_loss(
    prediction: torch.Tensor, targets: CreatedTargets, scoring: HeadScoring,
) -> torch.Tensor:
    """:func:`created_objects_terms`, scaled by ``scoring.scale`` (each term's
    reciprocal denominator in :data:`CREATED_TERMS` order) and summed, per
    record of the batch."""
    return _per_record(prediction, created_objects_terms(prediction, targets, scoring), scoring)


def _per_record(
    prediction: torch.Tensor, terms: torch.Tensor, scoring: HeadScoring,
) -> torch.Tensor:
    """A head's ``terms`` scaled and summed, per record of ``prediction``'s batch."""
    return per_row(scaled(terms, scoring.scale), int(prediction.shape[0]))


def _field_masks(
    mask: torch.Tensor, layout: RecordHeadLayout, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(records, fields)`` on ``device``: whether each record sets each
    field (any non-zero ``mask`` entry; a ``(records,)`` mask sets every
    field of its record) and, for a floating ``mask``, each record's weight
    on each field; None for a mask that only sets. Compared on the device,
    so the copy is the mask's own, page-locked in a prepared step."""
    mask = mask.to(device, non_blocking=True)
    if mask.dim() == 1:
        mask = mask.unsqueeze(-1).expand(-1, len(layout.fields))
    return mask != 0, mask.float() if mask.is_floating_point() else None


@dataclass(frozen=True)
class _FieldInputs:
    """A per-record head's targets as its loss reads them, on the device:
    ``target``, whether each record sets each field (``flags``, ``(records,
    fields)``) and the head's log-dispersions."""

    target: torch.Tensor
    flags: torch.Tensor
    log_dispersion: torch.Tensor


def _record_field_terms(
    prediction: torch.Tensor, inputs: _FieldInputs, layout: RecordHeadLayout,
) -> list[torch.Tensor]:
    """Each field's loss on every record, ``(records,)`` a field: its
    members' terms summed. A record that does not set the field is scored on
    a stand-in target of 0, so its term stays finite for the caller to drop."""
    records = prediction.shape[0]
    per_field = []
    for position, spec in enumerate(layout.fields):
        start, end = layout.slices[spec.name]
        first, last = layout.target_slices[spec.name]
        predicted = prediction[:, start:end].float().reshape(
            -1, spec.count, spec.type.width(spec.arity))
        wanted = torch.where(inputs.flags[:, position].unsqueeze(-1),
                             inputs.target[:, first:last], 0)
        terms = FIELD_KINDS[spec.type].terms(
            predicted, wanted, _field_scoring(spec, layout, inputs.log_dispersion))
        per_field.append(terms.reshape(records, -1).sum(-1).float())
    return per_field


def _field_scoring(spec, layout: RecordHeadLayout, log_dispersion: torch.Tensor) -> FieldScoring:
    """How ``spec`` is scored: its own log-dispersion when a negative
    binomial scores it."""
    dispersion = (log_dispersion[layout.dispersion_index[spec.name]]
                  if spec.type.has_magnitude else None)
    return FieldScoring(spec.arity, MAGNITUDE_CAP, dispersion)


def _dispersion_of(
    scoring: HeadScoring, mask: torch.Tensor, layout: RecordHeadLayout, device: torch.device,
) -> torch.Tensor:
    """The head's log-dispersions; without them, a stand-in for the
    fields a negative binomial scores, refused if any record sets one. Every
    field is scored on every record and the unset ones dropped, so a field
    no record sets still needs a dispersion to be scored with."""
    if scoring.log_dispersion is not None:
        return scoring.log_dispersion
    set_anywhere = (mask.detach().cpu() != 0)
    set_anywhere = set_anywhere.any(0) if set_anywhere.dim() == 2 else set_anywhere.any().expand(
        len(layout.fields))
    for position, spec in enumerate(layout.fields):
        if spec.type.has_magnitude and bool(set_anywhere[position]):
            raise ValueError(
                f"{spec.name} is scored by a negative binomial and needs "
                "its head's log-dispersions"
            )
    return torch.zeros(len(layout.dispersed), device=device)


@compiled_on_gpu
def _record_field_sums(
    prediction: torch.Tensor, inputs: _FieldInputs, weights: torch.Tensor | None,
    layout: RecordHeadLayout,
) -> torch.Tensor:
    """Each field's loss summed over the records that set it, each at its
    weight where ``weights`` is given."""
    sums = []
    for position, terms in enumerate(_record_field_terms(prediction, inputs, layout)):
        if weights is not None:
            terms = terms * weights[:, position]
        sums.append(torch.where(inputs.flags[:, position], terms, 0).sum())
    return torch.stack(sums)


@compiled_on_gpu
def _record_field_rows(
    prediction: torch.Tensor, inputs: _FieldInputs, layout: RecordHeadLayout,
) -> torch.Tensor:
    """Each field's loss on each record that sets it, zero elsewhere:
    ``(records, fields)``."""
    return torch.stack([
        torch.where(inputs.flags[:, position], terms, 0) for position, terms in enumerate(
            _record_field_terms(prediction, inputs, layout))
    ], dim=1)


def record_head_terms(
    prediction: torch.Tensor, targets: RecordHeadTargets, layout: RecordHeadLayout,
    scoring: HeadScoring,
) -> torch.Tensor:
    """A per-record head's loss by field, summed over the records that set
    it, in ``layout.terms`` order; a field's members are scored together
    (FR-079), under the field's one log-dispersion (``scoring.log_dispersion``,
    in ``layout.dispersed`` order).

    A floating ``targets.mask`` is each record's weight on the field under
    the rule mask (FR-061), zero where the record does not set it.
    """
    dispersion = _dispersion_of(scoring, targets.mask, layout, prediction.device)
    flags, weights = _field_masks(targets.mask, layout, prediction.device)
    target = targets.target.to(prediction.device, non_blocking=True)
    return _record_field_sums(
        prediction, _FieldInputs(target, flags, dispersion), weights, layout)


def record_head_row_terms(
    prediction: torch.Tensor, targets: RecordHeadTargets, layout: RecordHeadLayout,
    scoring: HeadScoring,
) -> torch.Tensor:
    """:func:`record_head_terms` before the sum over records, unweighted:
    ``(records, fields)``, each field's loss on each record that sets it and
    zero on the others (the deviance sample's per-record losses, research
    E4). ``targets.mask`` is ``(records, fields)`` or ``(records,)``; any
    non-zero entry sets the field."""
    dispersion = _dispersion_of(scoring, targets.mask, layout, prediction.device)
    flags, _weights = _field_masks(targets.mask, layout, prediction.device)
    target = targets.target.to(prediction.device, non_blocking=True)
    return _record_field_rows(prediction, _FieldInputs(target, flags, dispersion), layout)


def record_head_loss(
    prediction: torch.Tensor, targets: RecordHeadTargets, layout: RecordHeadLayout,
    scoring: HeadScoring,
) -> torch.Tensor:
    """A per-record head's loss: :func:`record_head_terms`, scaled by
    ``scoring.scale`` (each field's reciprocal denominator in ``layout.terms``
    order) and summed, per record of the batch."""
    return _per_record(prediction, record_head_terms(prediction, targets, layout, scoring), scoring)


def verdict_loss(
    prediction: torch.Tensor, targets: RecordHeadTargets, scoring: HeadScoring,
) -> torch.Tensor:
    """The verdict head's loss at ``[ACT]``: each record kind supervises only
    its own fields (:data:`VERDICT_LAYOUT`)."""
    return record_head_loss(prediction, targets, VERDICT_LAYOUT, scoring)


def global_loss(
    prediction: torch.Tensor, targets: RecordHeadTargets, scoring: HeadScoring,
) -> torch.Tensor:
    """The global head's loss at ``[GLOBAL]`` (:data:`GLOBAL_LAYOUT`)."""
    return record_head_loss(prediction, targets, GLOBAL_LAYOUT, scoring)
