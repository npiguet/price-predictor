"""The gates' arithmetic: thresholds, metrics over arrays already collected,
and gate 1's margins read from the per-entity head's outputs.

Gate 2's thresholds live in :mod:`effects.domain.damage_step_keywords`. Every
metric reports NaN where it has nothing to measure; the gates fail a NaN
margin as unmeasured. The margins live here rather than in the gate-1
command, so the training loop's progress reading imports no corpus or
checkpoint loader.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from effects.domain.effect_losses import magnitude_target
from effects.domain.entity_field_targets import EntityTargetBatch
from effects.domain.field_kinds import negative_binomial_deviance
from effects.domain.head_decoding import (
    expected_magnitude,
    field_outputs,
)
from effects.domain.input_layout import MAGNITUDE_CAP
from effects.domain.output_layout import (
    AFFECTED_INDEX,
    DISPERSION_INDEX,
    FIELDS_BY_NAME,
    HeadField,
)

# Gate thresholds (FR-118, FR-123): contract, not tuning.
GATE1_MIN_AFFECTED_F1_GAIN = 0.05
GATE1_MIN_ZONE_ACCURACY_GAIN = 0.05
GATE1_MIN_DEVIANCE_REDUCTION = 0.05
#: A zone outcome observed in fewer cells than this in the stratum is left out
#: of gate 1's balanced zone accuracy: one cell of a 3-cell
#: class would move it by a twelfth of a class's weight.
GATE1_MIN_ZONE_CLASS_CELLS = 10
GATE3_MAX_MEAN_COSINE = 0.5
GATE3_COSINE_PAIRS = 10_000
GATE3_MAX_TOP_COMPONENT = 0.30


def f1_score(predicted: np.ndarray, observed: np.ndarray) -> float:
    """Binary F1 over the affected output: affected or not."""
    predicted = np.asarray(predicted).astype(bool)
    observed = np.asarray(observed).astype(bool)
    if not observed.size:
        return float("nan")
    true_positive = float(np.sum(predicted & observed))
    if true_positive == 0:
        return 0.0
    precision = true_positive / float(np.sum(predicted))
    recall = true_positive / float(np.sum(observed))
    return 2 * precision * recall / (precision + recall)


def balanced_accuracy(
    predicted: np.ndarray, observed: np.ndarray,
    *, min_class_cells: int = GATE1_MIN_ZONE_CLASS_CELLS,
) -> float:
    """Accuracy averaged over the observed classes of at least
    ``min_class_cells`` cells, each weighing the same (FR-109), so always
    answering the dominant ``stayed`` scores as chance. NaN with fewer than
    two such classes: one class's accuracy is one a constant answer scores
    perfectly."""
    predicted = np.asarray(predicted)
    observed = np.asarray(observed)
    classes, cells = np.unique(observed, return_counts=True)
    kept = classes[cells >= min_class_cells]
    if kept.size < 2:
        return float("nan")
    return float(np.mean([
        np.mean(predicted[observed == outcome] == outcome) for outcome in kept
    ]))


def mean_deviance(
    predicted: np.ndarray, observed: np.ndarray, log_dispersion: np.ndarray,
) -> float:
    """Mean negative binomial deviance (FR-063), the count analogue of squared
    error: each observation under its predicted mean and the field's
    dispersion given. Tends to the Poisson deviance as the dispersion grows."""
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.size == 0:
        return float("nan")
    # Capped as the training loss caps it.
    observed = np.minimum(np.asarray(observed, dtype=np.float64), MAGNITUDE_CAP)
    deviance = negative_binomial_deviance(
        torch.from_numpy(predicted), torch.from_numpy(observed),
        torch.from_numpy(np.broadcast_to(
            np.asarray(log_dispersion, dtype=np.float64), predicted.shape,
        ).copy()),
    )
    return float(deviance.mean())


def constant_deviance(observed: np.ndarray, log_dispersion: float) -> float:
    """The mean deviance of the best constant prediction, the cells' mean: at a
    fixed dispersion the negative binomial's likelihood peaks there. NaN for
    no cell."""
    observed = np.minimum(np.asarray(observed, dtype=np.float64), MAGNITUDE_CAP)
    if not observed.size:
        return float("nan")
    return mean_deviance(np.full(observed.shape, observed.mean()), observed, log_dispersion)


@dataclass(frozen=True, slots=True)
class FieldCells:
    """One magnitude field's scored cells over a stratum: the predicted means
    and the targets, at the cap the training loss reads."""

    predicted: np.ndarray
    observed: np.ndarray

    def deviance(self, log_dispersion: float) -> float:
        return mean_deviance(self.predicted, self.observed, log_dispersion)

    def carries_signal(self, log_dispersion: float, deviance_floor: float) -> bool:
        """Whether the field's constant-prediction deviance is above the
        floor, as the control score keeps an output term (FR-068): a field
        that never moves in the stratum has nothing a model could gain on."""
        return constant_deviance(self.observed, log_dispersion) > deviance_floor


def per_field_deviance(
    cells: Mapping[str, FieldCells], scoring: np.ndarray, *,
    deviance_floor: float, read: np.ndarray | None = None,
) -> float:
    """The mean over the magnitude fields of each field's mean deviance, each
    field weighing the same whatever its cells.

    A field whose constant-prediction deviance under ``scoring`` is at or
    below ``deviance_floor`` is left out, so the fields kept do not depend on
    the model read. Each field is read under ``read``'s dispersions, else
    ``scoring``'s; both are in ``DISPERSED_FIELDS`` order. NaN when no field
    is kept: unmeasured, never zero.
    """
    read = scoring if read is None else read
    deviances = [
        field.deviance(read[DISPERSION_INDEX[name]])
        for name, field in cells.items()
        if field.carries_signal(scoring[DISPERSION_INDEX[name]], deviance_floor)
    ]
    return float(np.mean(deviances)) if deviances else float("nan")


def mean_pairwise_cosine(
    vectors: np.ndarray, *, pairs: int = GATE3_COSINE_PAIRS, seed: int = 42,
) -> float:
    """Mean cosine similarity over ``pairs`` random distinct pairs."""
    count = vectors.shape[0]
    if count < 2:
        return float("nan")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    # Drawn one at a time so a seed keeps picking the same pairs.
    rng = random.Random(seed)
    first = np.empty(pairs, dtype=np.intp)
    second = np.empty(pairs, dtype=np.intp)
    for k in range(pairs):
        i = rng.randrange(count)
        j = rng.randrange(count - 1)
        first[k], second[k] = i, (j + 1 if j >= i else j)
    dots = np.einsum("ij,ij->i", unit[first], unit[second])
    return float(dots.astype(np.float64).sum()) / pairs


def top_component_share(vectors: np.ndarray) -> float:
    """Fraction of total variance the largest principal component explains."""
    if vectors.shape[0] < 2:
        return float("nan")
    centred = (vectors - vectors.mean(axis=0, keepdims=True)).astype(np.float64)
    # The small scatter matrix's eigenvalues are the squared singular values,
    # far cheaper than an SVD; clamped since rounding can go a hair negative.
    variance = np.clip(np.linalg.eigvalsh(centred.T @ centred), 0.0, None)
    total = float(variance.sum())
    # No variance at all is every vector on one point: the whole collapse.
    return float(variance[-1] / total) if total > 0 else 1.0


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return float("nan")
    return 1.0 - float(np.dot(a, b)) / denominator


@dataclass(frozen=True, slots=True)
class GateOneMetrics:
    """One model's scores on the card-disjoint split's unique-text stratum."""

    affected_f1: float
    zone_outcome_accuracy: float
    #: :func:`per_field_deviance` under the dispersions gate 1 reads every
    #: model under, the main model's: a wider dispersion alone forgives a miss.
    mean_deviance: float
    #: The same fields' deviance under the model's own dispersions: printed
    #: beside it, never compared.
    own_dispersion_deviance: float


class MarginAccumulator:
    """The three margins' predictions and observations, chunk by chunk.

    Pooled over the whole pass rather than averaged per chunk, so a chunk with
    one affected entity weighs what that one entity does.
    """

    def __init__(
        self, fields, log_dispersion: torch.Tensor | None = None, *,
        deviance_floor: float, own_log_dispersion: torch.Tensor | None = None,
    ) -> None:
        """``log_dispersion`` is the per-entity log-dispersions, in
        ``DISPERSED_FIELDS`` order, the deviance is read under (gate 1's
        main model's); ``own_log_dispersion`` the model's own, read for the
        figure beside it, ``log_dispersion`` when None. A field whose
        constant-prediction deviance is at or below ``deviance_floor`` (the
        checkpoint's ``--deviance-floor``) is left out of the deviance."""
        self._magnitude_specs = [
            spec for spec in fields if spec.type.has_magnitude
        ]
        if self._magnitude_specs and log_dispersion is None:
            raise ValueError(
                "the deviance margin reads the model's own log-dispersions; "
                "pass them beside a count or signed-delta field"
            )
        self._log_dispersion = _host(log_dispersion)
        self._own_log_dispersion = (
            self._log_dispersion if own_log_dispersion is None
            else _host(own_log_dispersion)
        )
        self._deviance_floor = deviance_floor
        self._affected_pred: list[np.ndarray] = []
        self._affected_true: list[np.ndarray] = []
        self._zone_pred: list[np.ndarray] = []
        self._zone_true: list[np.ndarray] = []
        self._count_pred: dict[str, list[np.ndarray]] = {}
        self._count_true: dict[str, list[np.ndarray]] = {}

    def add(self, gathered: torch.Tensor, targets: EntityTargetBatch) -> None:
        """Fold one chunk in: the affected output wherever it trains, zone and
        magnitude only where they train (target affected, field present)."""
        real = targets.affected_scored
        self._affected_pred.append(
            (gathered[..., AFFECTED_INDEX][real] > 0).numpy().astype(np.int8)
        )
        self._affected_true.append(targets.affected_target[real].numpy().astype(np.int8))
        self._add_zone(gathered, targets)
        for spec in self._magnitude_specs:
            self._add_magnitude(spec, gathered, targets)

    def _add_zone(self, gathered: torch.Tensor, targets: EntityTargetBatch) -> None:
        zone = HeadField.ZONE_OUTCOME
        if zone not in targets.fields:
            return
        scored = targets.scored(zone)
        logits = field_outputs(gathered, FIELDS_BY_NAME[zone])[scored]
        if logits.numel():
            self._zone_pred.append(logits.argmax(-1).numpy())
            self._zone_true.append(targets.fields.values[zone][scored].numpy())

    def _add_magnitude(
        self, spec, gathered: torch.Tensor, targets: EntityTargetBatch,
    ) -> None:
        target = targets.fields.values.get(spec.name)
        if target is None:
            return
        scored = targets.scored(spec.name)
        slice_ = field_outputs(gathered, spec)[scored]
        if not slice_.numel():
            return
        self._count_pred.setdefault(spec.name, []).append(
            expected_magnitude(spec, slice_).numpy())
        self._count_true.setdefault(spec.name, []).append(
            magnitude_target(spec, target[scored]).numpy())

    def metrics(self) -> GateOneMetrics:
        """The three margins over everything added; NaN where nothing was."""
        cells = {
            name: FieldCells(_cat(predicted), _cat(self._count_true[name]))
            for name, predicted in self._count_pred.items()
        }
        return GateOneMetrics(
            affected_f1=f1_score(_cat(self._affected_pred), _cat(self._affected_true)),
            zone_outcome_accuracy=balanced_accuracy(
                _cat(self._zone_pred), _cat(self._zone_true),
            ),
            mean_deviance=self._deviance(cells, self._log_dispersion),
            own_dispersion_deviance=self._deviance(cells, self._own_log_dispersion),
        )

    def _deviance(self, cells: Mapping[str, FieldCells], read) -> float:
        return per_field_deviance(
            cells, self._log_dispersion, deviance_floor=self._deviance_floor, read=read,
        )


def _host(log_dispersion: torch.Tensor | None) -> np.ndarray | None:
    return None if log_dispersion is None else log_dispersion.detach().double().cpu().numpy()


def _cat(chunks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(chunks) if chunks else np.empty(0)
