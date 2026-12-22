"""Turning a converted card into its card embedding.

Hides the sealed encoder's network and its label heads, and how the
deterministic features are read off the card's text.
"""

from sealed.domain.card_encoder._card_encoder import CardEncoder
from sealed.domain.card_encoder._deterministic_features import parse_deterministic_features
from sealed.domain.card_encoder._sealed_encoder import (
    LABEL_HEAD_NAMES,
    SealedEncoderConfig,
    SealedEncoderModel,
)

__all__ = [
    "LABEL_HEAD_NAMES",
    "CardEncoder",
    "SealedEncoderConfig",
    "SealedEncoderModel",
    "parse_deterministic_features",
]
