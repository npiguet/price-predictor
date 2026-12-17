"""The heads beside the per-entity one, one row each.

A shipped head joins the per-entity loss at unit weight and is saved; a
training-only head is added for backward alone, at its own weight, and is
filtered out of the saved artifact (FR-060a, FR-063, FR-076). A new head is a
row of :data:`AUX_HEADS` and a module on ``EffectPredictor``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import torch

from effects.domain.output_layout import GLOBAL_LAYOUT, VERDICT_LAYOUT
from effects.domain.record_head_losses import (
    CreatedTargets,
    HeadScoring,
    RecordHeadTargets,
    created_objects_loss,
    created_objects_terms,
    global_loss,
    record_head_terms,
    verdict_loss,
)
from effects.domain.text_head_losses import ApiTargets, ValueTargets, api_loss, value_loss


class Head(StrEnum):
    """The heads beside the per-entity one, by the loss term each adds."""

    VERDICT = "verdict"
    CREATED_OBJECTS = "created_objects"
    #: Turn structure and day/night, which belong to no card or player.
    GLOBAL = "global"
    VALUE = "value"
    MLM = "mlm"
    API = "api"


class HeadInput(StrEnum):
    """What a head's loss reads."""

    #: The trunk's output, one row per record.
    TRUNK = "trunk"
    #: The batch's encoded ``e`` matrix, one row per unique text.
    ENCODED = "encoded"
    #: A masked second encoder pass over the batch's texts.
    MASKED_TOKENS = "masked_tokens"


def _verdict(predictor, hidden, targets: RecordHeadTargets, *, scale=None) -> torch.Tensor:
    return verdict_loss(
        predictor.verdict(hidden).float(), targets,
        HeadScoring(predictor.verdict_dispersion(), scale),
    )


def _created_objects(predictor, hidden, targets: CreatedTargets, *, scale=None) -> torch.Tensor:
    return created_objects_loss(
        predictor.created_objects(hidden).float(), targets,
        HeadScoring(predictor.created_objects_dispersion(), scale),
    )


def _global(predictor, hidden, targets: RecordHeadTargets, *, scale=None) -> torch.Tensor:
    return global_loss(
        predictor.global_outputs(hidden).float(), targets,
        HeadScoring(predictor.global_dispersion(), scale),
    )


def _verdict_terms(predictor, hidden, targets: RecordHeadTargets) -> torch.Tensor:
    return record_head_terms(
        predictor.verdict(hidden).float(), targets, VERDICT_LAYOUT,
        HeadScoring(predictor.verdict_dispersion()),
    )


def _created_objects_terms(predictor, hidden, targets: CreatedTargets) -> torch.Tensor:
    return created_objects_terms(
        predictor.created_objects(hidden).float(), targets,
        HeadScoring(predictor.created_objects_dispersion()),
    )


def _global_terms(predictor, hidden, targets: RecordHeadTargets) -> torch.Tensor:
    return record_head_terms(
        predictor.global_outputs(hidden).float(), targets, GLOBAL_LAYOUT,
        HeadScoring(predictor.global_dispersion()),
    )


def _value(predictor, matrix, targets: ValueTargets) -> torch.Tensor:
    """One row per line: the targets' ``matrix_rows`` name the row of ``matrix``
    each reads, so a text two lines share enters the value head once per line, by row
    index."""
    return value_loss(
        predictor.value_head(matrix[targets.matrix_rows]).float(), targets.values, targets.mask,
        log_dispersion=predictor.value_dispersion(),
    )


def _api(predictor, matrix, targets: ApiTargets) -> torch.Tensor:
    """One row per text the targets name: the matrix's first rows, which are
    every row but in a split step's piece, whose later rows are texts an
    earlier piece scores (``step_split``)."""
    matrix = matrix[: targets.types.shape[0]]
    keyed = predictor.param_key_head is not None
    return api_loss(
        predictor.api_type_head(matrix).float(), targets.types,
        predictor.param_key_head(matrix).float() if keyed else None,
        targets.keys if keyed else None,
    )


@dataclass(frozen=True, slots=True)
class HeadSpec:
    """One auxiliary head: what it reads, what it weighs, what it is made of."""

    head: Head
    reads: HeadInput
    #: The ``EffectPredictor`` modules that make up the head.
    modules: tuple[str, ...]
    #: The ``TrainEffectModelConfig`` field holding a training-only head's
    #: weight; None for a shipped head.
    weight_field: str | None = None
    #: ``(predictor, input, targets) -> loss``, a shipped head's also taking its
    #: loss denominators' reciprocals as ``scale`` (FR-062); None for the MLM
    #: head, whose term ``StepLossComputer.mlm_term`` computes from the token
    #: outputs of the step's masked copy.
    loss: Callable[..., torch.Tensor] | None = None
    #: A shipped head's ``(predictor, input, targets) -> per-term sums``, in
    #: nats over the batch's records and unscaled, in its loss-denominator
    #: term order (``loss_denominators.HEAD_TERMS``): what the control
    #: score's explained deviance reads term by term.
    terms: Callable[..., torch.Tensor] | None = None
    needs_api_vocabulary: bool = False

    @property
    def shipped(self) -> bool:
        return self.weight_field is None

    def weight(self, config) -> float:
        return 1.0 if self.weight_field is None else getattr(config, self.weight_field)


#: Every auxiliary head, shipped ones first, in the order the terms are summed:
#: reordered, a run would no longer repeat bit for bit.
AUX_HEADS: tuple[HeadSpec, ...] = (
    HeadSpec(Head.VERDICT, HeadInput.TRUNK, ("verdict_head",), loss=_verdict,
             terms=_verdict_terms),
    HeadSpec(
        Head.CREATED_OBJECTS, HeadInput.TRUNK, ("created_objects_head",),
        loss=_created_objects, terms=_created_objects_terms,
    ),
    HeadSpec(Head.GLOBAL, HeadInput.TRUNK, ("global_head",), loss=_global,
             terms=_global_terms),
    HeadSpec(
        Head.VALUE, HeadInput.ENCODED, ("value_head", "value_dispersion"),
        weight_field="value_weight",
        loss=_value,
    ),
    HeadSpec(
        Head.MLM, HeadInput.MASKED_TOKENS, ("mlm_head",), weight_field="mlm_weight",
    ),
    HeadSpec(
        Head.API, HeadInput.ENCODED, ("api_type_head", "param_key_head"),
        weight_field="api_weight", loss=_api,
        needs_api_vocabulary=True,
    ),
)

AUX_HEAD: dict[Head, HeadSpec] = {spec.head: spec for spec in AUX_HEADS}
SHIPPED_HEADS: tuple[HeadSpec, ...] = tuple(spec for spec in AUX_HEADS if spec.shipped)
TRAINING_HEADS: tuple[HeadSpec, ...] = tuple(
    spec for spec in AUX_HEADS if not spec.shipped
)
#: The modules filtered out of the saved artifact (FR-076, FR-059).
TRAINING_ONLY_MODULES: tuple[str, ...] = tuple(
    module for spec in TRAINING_HEADS for module in spec.modules
)
#: Their state-dict key prefixes: what saving drops and loading forgives.
TRAINING_ONLY_PREFIXES: tuple[str, ...] = tuple(
    f"{module}." for module in TRAINING_ONLY_MODULES
)
