"""What a step's device half reads: one prepared step, or a step too large for
the card prepared as pieces (``--halve-steps-over-gib``), each piece with its share of
the whole step's loss."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import torch

from effects.application.record_head_targets import HeadTargets
from effects.application.surface_batching import PreparedBatch
from effects.domain.aux_heads import Head
from effects.domain.effect_losses import EntityLossPlan, LossParts
from effects.domain.entity_field_targets import EntityTargetBatch
from effects.domain.output_layout import FieldSpec


@dataclass(frozen=True)
class PieceShare:
    """One piece's share of its step, by what each loss term averages over.

    Every term is averaged over its own rows (``loss_rows.per_row``): the
    per-entity and record heads' over the piece's records, the script-API and
    MLM terms over the texts the piece scores, the value term over its lines.
    Scaled by these shares, the pieces' terms sum to the whole step's.
    """

    #: The piece's records over the step's.
    records: float
    #: The texts whose text-head terms the piece scores over the step's texts.
    texts: float
    #: The value lines the piece scores over the step's.
    value_lines: float

    def of(self, head: Head) -> float:
        """The share ``head``'s term is scaled by."""
        if head is Head.VALUE:
            return self.value_lines
        if head in (Head.API, Head.MLM):
            return self.texts
        return self.records

    def scaled(
        self, loss: torch.Tensor, parts: LossParts, terms: dict[Head, torch.Tensor],
    ) -> tuple[torch.Tensor, LossParts, dict[Head, torch.Tensor]]:
        """The per-entity ``loss``, its ``parts`` and the heads' ``terms``,
        each scaled by its share."""
        if parts.values is not None:
            parts = replace(parts, values=parts.values * self.records)
        return (
            loss * self.records, parts,
            {head: term * self.of(head) for head, term in terms.items()},
        )


@dataclass
class DeviceStep:
    """One step as its device half reads it: tensors, and the rows ``e`` fills.

    ``batch`` keeps only what ``Materializer.materialize`` reads; the host
    intermediates are dropped, as the bulk of what a worker would pickle.
    """

    batch: PreparedBatch
    fields: tuple[FieldSpec, ...]
    targets: EntityTargetBatch
    heads: HeadTargets
    #: What the per-entity loss reads off ``targets``, picked ahead of the
    #: step: a training step's, built where the step is prepared so the
    #: training process does not; None, a scoring step's, has the loss build it.
    loss_plan: EntityLossPlan | None = None

    def pin(self) -> None:
        self.batch.pin()
        self.targets = self.targets.pinned()
        self.heads.pin()
        if self.loss_plan is not None:
            self.loss_plan = self.loss_plan.pinned()


class Piece(NamedTuple):
    """One piece of a split step and its share of the step's loss; a whole
    step is one piece with no share."""

    step: DeviceStep
    share: PieceShare | None


@dataclass
class SplitStep:
    """One training step prepared as pieces, which the trainer runs one after
    the other, their gradients accumulating, under one optimizer update and
    one step of the schedule. The share rides beside each piece rather than
    on its :class:`DeviceStep`, which the control score's kept caches pickle."""

    pieces: tuple[Piece, ...]

    def pin(self) -> None:
        for piece in self.pieces:
            piece.step.pin()


def pieces_of(prepared: DeviceStep | SplitStep) -> tuple[Piece, ...]:
    """What the trainer runs for one step: a split step's pieces, or the
    whole step as one."""
    return prepared.pieces if isinstance(prepared, SplitStep) else (Piece(prepared, None),)


def stripped(batch: PreparedBatch) -> PreparedBatch:
    """A prepared batch without the host intermediates no device half reads."""
    return replace(
        batch, texts={}, staged=replace(batch.staged, prepared=[]), surfaces=[],
        value_lines=(),
    )
