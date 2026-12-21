"""A training step too large for the card, cut into two pieces after it was
drawn whole (``--halve-steps-over-gib``).

The step is prepared as one, so every draw (keyword expansion, context
dropout, the MLM mask, the lethality copies) is the one the whole step makes,
whatever the threshold. Each piece is then built from what was drawn: its
half of the records' surfaces collated anew, the texts they read cut out of
the step's encoder inputs, and its share of the step's MLM mask.

A text both halves read is encoded in both, since each piece's trunk reads its
``e``, but its text-head terms (the script-API head's, the MLM pass's) are the
first piece's alone, and a value line both read is scored in the first piece
alone: the pieces' terms, each scaled by its :class:`PieceShare`, sum to the
whole step's, and so do their gradients. A piece lists the texts it scores
first, so those heads read the first rows of its ``e`` matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from effects.application.device_step import DeviceStep, Piece, PieceShare, SplitStep
from effects.application.head_target_builders import ApiTargetBuilder, value_batch
from effects.application.input_masking import apply_masks
from effects.application.mlm_masking import MaskedTokens
from effects.application.record_head_targets import HeadTargets, shipped_head_targets
from effects.application.surface_batching import PreparedBatch, SurfaceBatcher
from effects.application.text_staging import StagedTexts
from effects.domain.aux_heads import Head
from effects.domain.effect_losses import EntityLossPlan
from effects.domain.output_layout import FieldSpec
from effects.domain.surface_collation import collate_surfaces, entity_target_tensors
from effects.domain.value_targets import ValueLine

if TYPE_CHECKING:
    from effects.application.step_preparation import StepRows

#: How many pieces a split step is cut into.
PIECES = 2


@dataclass(frozen=True)
class DrawnStep:
    """A whole step as drawn, before it is stripped: its rows, its batch with
    the host intermediates, and its heads' targets."""

    rows: StepRows
    batch: PreparedBatch
    heads: HeadTargets
    fields: tuple[FieldSpec, ...]


@dataclass
class _Scored:
    """What the pieces before this one already score: texts and value lines."""

    texts: set[str] = field(default_factory=set)
    lines: set[ValueLine] = field(default_factory=set)


def split_step(drawn: DrawnStep, batcher: SurfaceBatcher, api: ApiTargetBuilder) -> SplitStep:
    """``drawn`` as :data:`PIECES` pieces, the first and second half of its
    rows (its records, then their lethality copies), each built from what the
    whole step drew. ``batcher`` is the step's own; it reads each piece's
    lines again and draws nothing."""
    count = len(drawn.rows.records)
    half = -(-count // PIECES)
    splitter = _Splitter(drawn, batcher, api)
    return SplitStep(tuple(
        splitter.piece(slice(start, min(start + half, count)))
        for start in range(0, count, half)
    ))


@dataclass
class _Splitter:
    """Cuts pieces out of ``drawn``, in order, through the step's own
    ``batcher`` and ``api`` builder; ``scored`` is what earlier pieces
    score."""

    drawn: DrawnStep
    batcher: SurfaceBatcher
    api: ApiTargetBuilder
    scored: _Scored = field(default_factory=_Scored)

    def piece(self, rows: slice) -> Piece:
        """One piece: the step's ``rows``, the texts its surfaces read, and the
        text-head targets of the texts and lines no earlier piece scores."""
        drawn, scored = self.drawn, self.scored
        records = drawn.rows.records[rows]
        weights = drawn.rows.weights[rows]
        surfaces = drawn.batch.surfaces[rows]
        whole = drawn.batch.staged.rows
        found = self.batcher.batch_lines(records)
        texts = sorted(found.texts, key=whole.__getitem__)
        owned = [text for text in texts if text not in scored.texts]
        order = owned + [text for text in texts if text in scored.texts]
        lines = [line for line in found.value_lines() if line not in scored.lines]
        scored.texts.update(owned)
        scored.lines.update(lines)

        pick = torch.tensor([whole[text] for text in order], dtype=torch.long)
        staged = _staged(drawn.batch.staged, order, pick)
        targets = entity_target_tensors(surfaces, drawn.rows.targets[rows], drawn.fields, weights)
        heads = shipped_head_targets(records, weights)
        heads.update(self._text_heads(staged, owned, lines))
        return Piece(DeviceStep(
            batch=PreparedBatch(
                texts={}, staged=staged, surfaces=[],
                inputs=_inputs(surfaces, pick, len(whole), self.batcher),
            ),
            fields=drawn.fields, targets=targets, heads=heads,
            loss_plan=EntityLossPlan.of(targets, drawn.fields),
        ), PieceShare(
                records=len(records) / len(drawn.rows.records),
                texts=len(owned) / max(len(whole), 1),
                value_lines=len(lines) / max(len(drawn.batch.value_lines), 1),
        ))

    def _text_heads(
        self, staged: StagedTexts, owned: list[str], lines: Sequence[ValueLine],
    ) -> HeadTargets:
        """The text heads' targets the piece scores: its ``owned`` texts (its
        matrix's first rows) and its value ``lines``, under the heads the
        whole step has targets for."""
        drawn = self.drawn
        heads = HeadTargets()
        if Head.VALUE in drawn.heads and lines:
            heads[Head.VALUE] = value_batch(lines, staged.rows)
        if Head.API in drawn.heads and owned:
            heads[Head.API] = self.api.batch(owned, drawn.batch.texts)
        copy = _mlm_copy(drawn, staged, owned)
        if copy is not None:
            heads[Head.MLM] = copy
        return heads

def _staged(whole: StagedTexts, order: list[str], pick: torch.Tensor) -> StagedTexts:
    """The piece's texts in ``order``, cut out of the step's staged texts at
    their rows ``pick``."""
    if not order:
        return StagedTexts({}, [], None, None)
    return StagedTexts(
        rows={text: row for row, text in enumerate(order)}, prepared=[],
        encoder_inputs=(None if whole.encoder_inputs is None
                        else _rows_of(whole.encoder_inputs, pick)),
        taxonomy_vectors=(None if whole.taxonomy_vectors is None
                          else whole.taxonomy_vectors.index_select(0, pick)),
    )


def _rows_of(inputs: dict[str, torch.Tensor], pick: torch.Tensor,
             width: int | None = None) -> dict[str, torch.Tensor]:
    """``inputs``' rows ``pick``, padded to ``width``, by default their own
    longest: what collating those texts alone gives."""
    picked = {key: value.index_select(0, pick) for key, value in inputs.items()}
    if width is None:
        width = int(picked["attention_mask"].sum(dim=1).max())
    return {key: value[:, :width].contiguous() for key, value in picked.items()}


def _inputs(surfaces: list, pick: torch.Tensor, texts: int, batcher: SurfaceBatcher):
    """The piece's surfaces collated, each ``e`` row renumbered from the
    step's matrix to the piece's, then the variant's masks."""
    spec = batcher.spec
    inputs = collate_surfaces(surfaces, e_dim=spec.e_dim, widths=spec.widths)
    if texts:
        renumbered = torch.full((texts,), -1, dtype=torch.long)
        renumbered[pick] = torch.arange(pick.numel())
        e_rows = inputs.e_rows
        inputs = replace(inputs, e_rows=torch.where(
            e_rows >= 0, renumbered[e_rows.clamp(min=0)], e_rows,
        ))
    return apply_masks(inputs, spec.masks)


def _mlm_copy(drawn: DrawnStep, staged: StagedTexts, owned: list[str]) -> MaskedTokens | None:
    """The step's MLM copy at the piece's ``owned`` texts, as wide as its
    ``staged`` inputs; None where the step has none, the piece owns no text or
    the copy masks none of them."""
    masked = drawn.heads.get(Head.MLM)
    if masked is None or not owned:
        return None
    return _masked_rows(
        masked, torch.tensor([drawn.batch.staged.rows[text] for text in owned]),
        width=staged.encoder_inputs["attention_mask"].shape[1],
    )

def _masked_rows(masked: MaskedTokens, rows: torch.Tensor, *, width: int) -> MaskedTokens | None:
    """The step's MLM copy at its ``rows``, in that order and as wide as the
    piece's inputs (``width``), with the positions masked there; None where
    it masks none of them."""
    whole_width = masked.inputs["token_ids"].shape[1]
    renumbered = torch.full((masked.rows,), -1, dtype=torch.long)
    renumbered[rows] = torch.arange(rows.numel())
    row = renumbered[masked.positions // whole_width]
    kept = row >= 0
    if not bool(kept.any()):
        return None
    return MaskedTokens(
        inputs=_rows_of(masked.inputs, rows, width),
        positions=row[kept] * width + masked.positions[kept] % whole_width,
        targets=masked.targets[kept],
    )
