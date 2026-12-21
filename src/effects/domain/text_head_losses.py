"""The text heads' losses: the value head's, the masked-token head's and the
script-API head's, one row per encoded text (FR-058, FR-058b).

A row's loss is averaged over the rows of the pass
(:func:`~effects.domain.loss_rows.per_row`).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as functional

from effects.domain.field_kinds import FIELD_KINDS, FieldScoring
from effects.domain.field_types import FieldType
from effects.domain.head_targets import HeadTargetParts
from effects.domain.loss_rows import Rows, compiled_on_gpu, per_row
from effects.domain.output_layout import (
    AT_LEAST_SLICES,
    AT_LEAST_STEPS,
    VALUE_DISPERSED,
    VALUE_SLICES,
)
from effects.domain.value_targets import VALUE_TARGETS


@dataclass(frozen=True, slots=True)
class ValueTargets(HeadTargetParts):
    """The value head's targets, one row per line (FR-058): ``values`` and
    ``mask`` ``(lines, targets)``, and ``matrix_rows[i]`` the row of the batch's ``e``
    matrix line ``i``'s text is encoded at."""

    ON_DEVICE: ClassVar[tuple[str, ...]] = ("values", "matrix_rows")

    values: torch.Tensor
    mask: torch.Tensor
    matrix_rows: torch.Tensor


@dataclass(frozen=True, slots=True)
class ApiTargets(HeadTargetParts):
    """The script-API head's targets, one row per text: ``types`` the API type
    (``-1`` for none), ``keys`` the multi-hot of parameter keys."""

    ON_DEVICE: ClassVar[tuple[str, ...]] = ("keys",)

    types: torch.Tensor
    keys: torch.Tensor


def at_least_targets(amounts: torch.Tensor) -> torch.Tensor:
    """``(n,)`` amounts as ``(n, AT_LEAST_STEPS)`` bits: column k-1 is ``|amount| >= k``."""
    steps = torch.arange(
        1, AT_LEAST_STEPS + 1, device=amounts.device, dtype=amounts.dtype,
    )
    return (amounts.abs().unsqueeze(-1) >= steps).to(amounts.dtype)


_VALUE_DISPERSION_INDEX: dict[str, int] = {
    name: i for i, name in enumerate(VALUE_DISPERSED)
}


def value_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    *, log_dispersion: torch.Tensor | None = None,
) -> torch.Tensor:
    """The value head's loss, one row per unique text (FR-058, FR-058b): the
    per-entity fields' losses by type, plus each amount's at-least bits;
    ``log_dispersion`` in :data:`VALUE_DISPERSED` order.

    Scored a field type at a time, every row and target of the type in one
    call, the targets a row does not state zeroed out of the sum: a call
    per target cost the host a row selection and a handful of launches each,
    the largest share of a training step's loss. A target's loss at a row it
    does not state is computed on a stand-in target of 0, so it stays finite
    and its zero weight never makes a NaN gradient.
    """
    if log_dispersion is None and any(kind.has_magnitude for kind in _GROUP_TYPES):
        raise ValueError(
            "the value head's amounts are scored by a negative binomial "
            "and need the head's log-dispersions"
        )
    device = prediction.device
    total = _value_columns(device).value_sum(
        prediction, target.to(device, non_blocking=True),
        mask.detach().to(device, non_blocking=True).bool(), log_dispersion,
    )
    return per_row(total, int(prediction.shape[0]))


@dataclass(frozen=True)
class _ValueGroup:
    """The value targets of one field type: their positions in
    :data:`VALUE_TARGETS`, their output columns ``(targets, width)`` and,
    for a type with a magnitude, their log-dispersions' positions."""

    type: FieldType
    targets: torch.Tensor
    columns: torch.Tensor
    dispersion: torch.Tensor


@dataclass(frozen=True)
class _ValueColumns:
    """Every index the value loss reads, on one device: each type's group,
    and the at-least amounts' positions and bit columns ``(amounts, steps)``."""

    groups: tuple[_ValueGroup, ...]
    at_least_targets: torch.Tensor
    at_least: torch.Tensor

    @compiled_on_gpu
    def value_sum(
        self, prediction: torch.Tensor, target: torch.Tensor, stated: torch.Tensor,
        log_dispersion: torch.Tensor | None,
    ) -> torch.Tensor:
        """:func:`value_loss` summed over its rows, every input on one device."""
        predicted = prediction.float()
        total = prediction.new_zeros((), dtype=torch.float32)
        for group in self.groups:
            picked = stated.index_select(1, group.targets)
            wanted = torch.where(picked, target.index_select(1, group.targets), 0)
            dispersion = (log_dispersion.index_select(0, group.dispersion)
                          if group.type.has_magnitude else None)
            # Uncapped: a stated amount is the text's own, which no game compounds.
            terms = FIELD_KINDS[group.type].terms(
                predicted[:, group.columns], wanted, FieldScoring(1, None, dispersion),
            )
            total = total + torch.where(picked, terms, 0).sum()
        picked = stated.index_select(1, self.at_least_targets)
        amounts = torch.where(picked, target.index_select(1, self.at_least_targets), 0)
        # Averaged over the steps, so forty bits weigh what one binary target
        # does rather than dominating the encoder's gradient.
        bits = functional.binary_cross_entropy_with_logits(
            predicted[:, self.at_least], at_least_targets(amounts.float()), reduction="none",
        ).sum(-1) / AT_LEAST_STEPS
        return total + torch.where(picked, bits, 0).sum()


#: The field types the value targets take, in their first target's order.
_GROUP_TYPES: tuple[FieldType, ...] = tuple(dict.fromkeys(t for _n, t in VALUE_TARGETS))


@functools.cache
def _value_columns(device: torch.device) -> _ValueColumns:
    """The value loss's indices on ``device``, built once per device."""
    def on_device(values) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.long).to(device)

    by_type: dict[FieldType, list[int]] = {}
    for index, (_name, field_type) in enumerate(VALUE_TARGETS):
        by_type.setdefault(field_type, []).append(index)
    groups = []
    for field_type, indices in by_type.items():
        names = [VALUE_TARGETS[index][0] for index in indices]
        groups.append(_ValueGroup(
            field_type, on_device(indices),
            on_device([list(range(*VALUE_SLICES[name])) for name in names]),
            on_device([_VALUE_DISPERSION_INDEX[name] for name in names]
                      if field_type.has_magnitude else []),
        ))
    amounts = [index for index, (name, _type) in enumerate(VALUE_TARGETS)
               if name in AT_LEAST_SLICES]
    return _ValueColumns(
        tuple(groups), on_device(amounts),
        on_device([list(range(*AT_LEAST_SLICES[VALUE_TARGETS[index][0]]))
                   for index in amounts]),
    )


def mlm_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, rows: int,
) -> torch.Tensor:
    """Cross-entropy at the masked positions, per text of the pass."""
    return per_row(functional.cross_entropy(logits, targets, reduction="sum"), rows)


def api_loss(
    type_logits: torch.Tensor,
    type_targets: torch.Tensor,
    key_logits: torch.Tensor | None,
    key_targets: torch.Tensor | None,
) -> torch.Tensor:
    """Script-API classification from ``e``, one row per text: the API type's
    cross-entropy plus every parameter key's binary cross-entropy. The keys
    are None for a run whose sidecars name no parameter key, which builds no
    key head."""
    rows = int(type_logits.shape[0])
    total = None
    # A line with no API type carries -1 and is skipped.
    known = Rows.of(type_targets.detach().cpu() >= 0, type_logits.device)
    if not known.empty:
        total = functional.cross_entropy(
            known.select(type_logits),
            known.select(type_targets).to(type_logits.device, non_blocking=True),
            reduction="sum",
        )
    if key_logits is not None and key_targets is not None:
        keys = functional.binary_cross_entropy_with_logits(
            key_logits, key_targets.float(), reduction="sum",
        )
        total = keys if total is None else total + keys
    if total is None:
        return type_logits.new_zeros(())
    return per_row(total, rows)
