"""A step's device half: one prepared step's losses, training's and validation's.

Both read the same computer, so the number validation prints is the objective
training descends.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from typing import Protocol

import torch

from effects.application.device_step import DeviceStep, PieceShare
from effects.application.mlm_masking import MaskedTokens
from effects.application.record_head_targets import HeadTargets
from effects.application.surface_batching import EncodedBatch, Materializer
from effects.application.train_effect_model import TrainEffectModelConfig
from effects.domain.ability_encoder import AbilityEncoder
from effects.domain.aux_heads import (
    AUX_HEADS,
    SHIPPED_HEADS,
    TRAINING_HEADS,
    Head,
    HeadInput,
)
from effects.domain.effect_losses import EntityLossScoring, LossParts, per_entity_loss
from effects.domain.effect_predictor import EffectPredictor
from effects.domain.loss_denominators import HEAD_TERMS, HeadScales, LossDenominators
from effects.domain.selection_set import deviance_item
from effects.domain.text_head_losses import mlm_loss


def autocast_enabled(device: torch.device) -> bool:
    """Whether the forward pass and loss run under bf16 autocast: CUDA only,
    and only when the card supports bf16.

    Guarded on ``device_count()`` because under ``CUDA_VISIBLE_DEVICES=""``
    ``is_available()`` can still be true and ``is_bf16_supported()`` would
    raise rather than read as unsupported.
    """
    return (
        device.type == "cuda"
        and torch.cuda.device_count() > 0
        and torch.cuda.is_bf16_supported()
    )


def read_back(scalars: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Device scalars as floats by name, in one synchronization.

    Stacked in float64, so each value is the one ``float()`` would have read;
    moved to the first one's device, because a group with no gradient reports
    its norm as a host zero.
    """
    if not scalars:
        return {}
    values = list(scalars.values())
    device = values[0].device
    stacked = torch.stack([
        value.detach().to(device, torch.float64) for value in values
    ])
    return dict(zip(scalars, stacked.tolist()))


@dataclass
class StepLoss:
    """One batch's losses, on the device."""

    #: What backward runs on: ``shipped`` plus the weighted training-only
    #: heads, the MLM term among them.
    total: torch.Tensor
    #: The objective validation scores and the train line prints: the
    #: per-entity loss and the shipped heads.
    shipped: torch.Tensor
    parts: LossParts
    terms: dict[str, torch.Tensor]
    #: The per-entity head's output at each target entity, detached.
    gathered: torch.Tensor | None = None
    #: Every shipped record head's terms in nats per record, unscaled,
    #: named by ``selection_set.deviance_item``; empty unless asked for.
    head_parts: LossParts = field(default_factory=LossParts)


def combine_terms(
    loss: torch.Tensor, terms: Mapping[str, torch.Tensor],
    weights: Mapping[Head, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(total, shipped)`` from the per-entity loss and the head terms (FR-060a).

    Shipped heads join at unit weight, training-only heads at their own
    weights for backward alone. Summed in :data:`AUX_HEADS` order, which is
    part of what makes a run repeat bit for bit.
    """
    shipped = reduce(operator.add, (
        terms[spec.head] for spec in SHIPPED_HEADS if spec.head in terms
    ), loss)
    total = reduce(operator.add, (
        weights[spec.head] * terms[spec.head] for spec in TRAINING_HEADS
        if spec.head in terms
    ), shipped)
    return total, shipped


def summed_losses(losses: Sequence[StepLoss]) -> StepLoss:
    """A split step's pieces' losses as the whole step's: each piece's terms
    are already scaled by its share (``PieceShare``), so they sum. ``total``
    is detached, its pieces having had their backward; no ``gathered``."""
    if len(losses) == 1:
        return losses[0]
    terms: dict[str, torch.Tensor] = {}
    for loss in losses:
        for head, value in loss.terms.items():
            terms[head] = value if head not in terms else terms[head] + value
    return StepLoss(
        total=reduce(operator.add, (loss.total.detach() for loss in losses)),
        shipped=reduce(operator.add, (loss.shipped for loss in losses)),
        parts=summed_parts([loss.parts for loss in losses]),
        terms=terms,
    )


def summed_parts(parts: Sequence[LossParts]) -> LossParts:
    """``parts`` summed by name, each name where its first holder has it; no
    host index reaches the device."""
    held = [part for part in parts if part]
    if not held:
        return LossParts()
    names = tuple(dict.fromkeys(name for part in held for name in part.names))
    indexed = [(part, {name: row for row, name in enumerate(part.names)}) for part in held]
    return LossParts(names, torch.stack([_summed_by_name(indexed, name) for name in names]))


def _summed_by_name(indexed: list[tuple[LossParts, dict[str, int]]], name: str) -> torch.Tensor:
    """``name``'s value summed over every part holding it, in part order;
    each part comes with its row of each name."""
    return reduce(operator.add, (part.values[index[name]] for part, index in indexed
                                 if name in index))


@dataclass(frozen=True)
class LossRequest:
    """What one :meth:`StepLossComputer.device_loss` call is asked for.

    ``step`` is a training step's place in the run, for the noise on ``e``;
    ``report_parts`` keeps each per-entity field's term, stacked on the
    device; ``head_parts`` each shipped record head's term too
    (:meth:`StepLossComputer.record_head_parts`), which the control score's
    deviance reads. ``share`` is a split step's piece's share of the step's
    loss, which scales its terms; None for a whole step.
    """

    step: int | None = None
    report_parts: bool = False
    head_parts: bool = False
    share: PieceShare | None = None


class TrainedModules(Protocol):
    """What a step's losses read off the run: the two modules it trains."""

    encoder: AbilityEncoder
    predictor: EffectPredictor


class StepLossComputer:
    """One prepared step's losses on the device, for training and validation
    alike."""

    def __init__(self, config: TrainEffectModelConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        #: bf16 autocast on CUDA (FR-095).
        self.autocast: bool = autocast_enabled(device)
        #: The training-only heads' weights in the backward total (FR-060a).
        self.weights: dict[Head, float] = {
            spec.head: spec.weight(config) for spec in TRAINING_HEADS
        }
        #: Each shipped term's reciprocal loss denominator (FR-062); None
        #: scores every term in nats, as before the startup pre-pass sets them.
        self.scales: HeadScales | None = None

    def use_denominators(self, denominators: LossDenominators | None) -> None:
        """Divide every shipped term by its denominator from now on, for
        training and validation alike; None stops dividing."""
        self.scales = (
            None if denominators is None else HeadScales.of(denominators, self.device)
        )

    def _autocast(self):
        """bf16 autocast on CUDA (FR-095); a no-op context elsewhere."""
        return torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.autocast,
        )

    def device_loss(
        self, prepared: DeviceStep, modules: TrainedModules,
        materializer: Materializer, request: LossRequest = LossRequest(),
    ) -> StepLoss:
        """One prepared step's losses, as ``request`` asks: the device half.

        Autocast encloses ``materialize`` too, because the encoder's forward
        runs there, over the step's MLM copy too when it has one; backward and
        the optimizer step stay outside it (bf16 needs no grad scaler).
        """
        masked: MaskedTokens | None = prepared.heads.get(Head.MLM)
        with self._autocast():
            masked_hidden = None
            if masked is None:
                materialized = materializer.materialize(
                    prepared.batch, modules.encoder, step=request.step)
            else:
                materialized, masked_hidden = materializer.materialize_with_copy(
                    prepared.batch, modules.encoder, masked, step=request.step)
            encoded = materialized.encoded
            hidden = modules.predictor(materialized.inputs)
            targets = prepared.targets
            gathered = modules.predictor.per_entity_at(
                hidden, targets.index.to(self.device, non_blocking=True),
            )
            loss, parts = per_entity_loss(
                gathered, targets,
                EntityLossScoring(
                    fields=prepared.fields,
                    log_dispersion=modules.predictor.per_entity_dispersion(),
                    scale=None if self.scales is None else self.scales.per_entity,
                    report_parts=request.report_parts, plan=prepared.loss_plan,
                ),
            )
            terms = self.head_terms(prepared.heads, encoded, modules.predictor, hidden)
            if masked_hidden is not None:
                terms[Head.MLM] = self.mlm_term(masked, masked_hidden, modules.predictor)
            extra = (self.record_head_parts(prepared.heads, modules.predictor, hidden,
                                            records=int(targets.affected_target.shape[0]))
                     if request.head_parts else LossParts())
        if request.share is not None:
            loss, parts, terms = request.share.scaled(loss, parts, terms)
        total, shipped = combine_terms(loss, terms, self.weights)
        return StepLoss(
            total=total, shipped=shipped, parts=parts, terms=terms,
            gathered=gathered.detach(),
            head_parts=extra,
        )

    def record_head_parts(self, targets: HeadTargets, predictor, hidden, *,
                          records: int) -> LossParts:
        """Each shipped record head's terms in nats per record over the
        batch's ``records``, unscaled and weighed as the step's targets weigh
        them (the run's rule mask), named ``<head>.<term>``; a head the step
        has no targets for has no terms."""
        names: list[str] = []
        values: list[torch.Tensor] = []
        for spec in SHIPPED_HEADS:
            given = targets.get(spec.head)
            if spec.terms is None or given is None:
                continue
            sums = spec.terms(predictor, hidden, given.to(self.device))
            names += [deviance_item(spec.head.value, term) for term in HEAD_TERMS[spec.head.value]]
            values.append(sums.detach().double())
        if not names:
            return LossParts()
        return LossParts(tuple(names), torch.cat(values) / max(records, 1))

    def head_terms(
        self, targets: HeadTargets, encoded: EncodedBatch, predictor, hidden,
    ) -> dict[str, torch.Tensor]:
        """Every head's loss term but the MLM pass's, as device tensors; a head
        the host half prepared no targets for is not computed."""
        inputs = {HeadInput.TRUNK: hidden, HeadInput.ENCODED: encoded.matrix}
        terms: dict[str, torch.Tensor] = {}
        for spec in AUX_HEADS:
            if spec.loss is None:
                continue
            given = targets.get(spec.head)
            source = inputs.get(spec.reads)
            if given is None or source is None:
                continue
            terms[spec.head] = spec.loss(
                predictor, source, given.to(self.device),
                **self._scale_of(spec),
            )
        return terms

    def _scale_of(self, spec) -> dict[str, torch.Tensor | None]:
        """The ``scale`` keyword a shipped head's loss takes once denominators
        are set; none otherwise."""
        if self.scales is None or not spec.shipped:
            return {}
        return {"scale": self.scales.heads.get(spec.head)}

    def mlm_term(self, masked: MaskedTokens, token_hidden: torch.Tensor,
                 predictor) -> torch.Tensor:
        """The MLM term over the masked copy's token outputs at its masked
        positions, ``token_hidden``, under the caller's autocast. Its weight
        joins it in :func:`combine_terms`, among the training-only heads'."""
        targets = masked.targets.to(self.device, non_blocking=True)
        return mlm_loss(predictor.mlm_head(token_hidden).float(), targets, rows=masked.rows)
