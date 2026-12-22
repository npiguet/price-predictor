"""The price transformer's shape, a price estimate, evaluation metrics and price buckets.

The two bucket schemes: ``SAMPLING_BUCKETS`` (4 buckets) drives the sampler that
oversamples expensive cards during training, coarse because fine slices would
create high-variance per-bucket counts; ``REPORTING_BUCKETS`` (6 buckets) breaks
down the evaluation's error metrics, finer at the low end where most cards live.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "REPORTING_BUCKETS",
    "SAMPLING_BUCKETS",
    "BucketScheme",
    "EvaluationMetrics",
    "PriceBucket",
    "PriceEstimate",
    "TrainedModel",
    "TransformerConfig",
]


@dataclass(frozen=True)
class PriceEstimate:
    """The system's predicted card price, in euros."""

    predicted_price_eur: float
    model_version: str

    def __post_init__(self) -> None:
        if self.predicted_price_eur < 0:
            raise ValueError("predicted_price_eur must be >= 0")
        if not self.model_version:
            raise ValueError("model_version must not be empty")


@dataclass(frozen=True)
class EvaluationMetrics:
    """Accuracy metrics from model evaluation."""

    mean_absolute_error_eur: float
    median_percentage_error: float
    median_log_error: float
    top_20_overlap: float
    sample_count: int


@dataclass(frozen=True)
class TrainedModel:
    """Metadata about a trained prediction model."""

    model_version: str
    training_date: str
    card_count: int
    price_range_min_eur: float
    price_range_max_eur: float
    metrics: EvaluationMetrics | None = None


@dataclass(frozen=True)
class TransformerConfig:
    """Immutable configuration for reconstructing a transformer model architecture.

    log_offset controls the price transform used during training and inference:
        target  = log(price + log_offset)
        inverse = exp(prediction) - log_offset

    A smaller offset (e.g. 0.5) gives more gradient signal to mid/high-price
    cards; the default of 2.0 preserves backward compatibility.
    """

    d_model: int
    n_layers: int
    n_heads: int
    ff_dim: int
    max_seq_len: int
    vocab_size: int
    dropout: float
    regression_hidden_dim: int = 64
    log_offset: float = 2.0
    meta_dim: int = 15  # must match printing_data_encoder.encode_printing_data output length

    def __post_init__(self) -> None:
        self._require_positive_sizes()
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.log_offset <= 0.0:
            raise ValueError(f"log_offset must be > 0, got {self.log_offset}")

    def _require_positive_sizes(self) -> None:
        for name in (
            "d_model", "n_layers", "n_heads", "ff_dim",
            "max_seq_len", "vocab_size", "regression_hidden_dim", "meta_dim",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")

    @property
    def pooled_dim(self) -> int:
        """Width of the pooled card vector — ``cat([max_pool, mean_pool])`` over
        the encoder's token outputs (mirrors ``SealedEncoderConfig.pooled_dim``)."""
        return 2 * self.d_model


@dataclass(frozen=True)
class PriceBucket:
    """A half-open price interval ``[low, high)`` with a human label."""

    label: str
    low: float
    high: float

    def contains(self, price_eur: float) -> bool:
        return self.low <= price_eur < self.high


@dataclass(frozen=True)
class BucketScheme:
    """An ordered tuple of non-overlapping ``PriceBucket``s covering [0, ∞)."""

    buckets: tuple[PriceBucket, ...]

    def index_for(self, price_eur: float) -> int:
        """Return the index of the bucket that contains ``price_eur``.

        Falls back to the last bucket for any price beyond the highest bound;
        the schemes defined here all extend to ``inf`` so the fallback is
        only reached for negative inputs (treated as the lowest bucket).
        """
        if price_eur < 0:
            return 0
        for i, bucket in enumerate(self.buckets):
            if bucket.contains(price_eur):
                return i
        return len(self.buckets) - 1

    def __len__(self) -> int:
        return len(self.buckets)

    def __iter__(self):
        return iter(self.buckets)


SAMPLING_BUCKETS = BucketScheme((
    PriceBucket("<€2",     0.0,  2.0),
    PriceBucket("€2–10",   2.0,  10.0),
    PriceBucket("€10–50",  10.0, 50.0),
    PriceBucket(">€50",    50.0, math.inf),
))


REPORTING_BUCKETS = BucketScheme((
    PriceBucket("<€0.10",       0.0,  0.1),
    PriceBucket("€0.10–0.50",   0.1,  0.5),
    PriceBucket("€0.50–2",      0.5,  2.0),
    PriceBucket("€2–10",        2.0,  10.0),
    PriceBucket("€10–50",       10.0, 50.0),
    PriceBucket(">€50",         50.0, math.inf),
))
