"""Persistence for the sealed encoder.

Saves only encoder weights (``token_encoder.*`` + ``card_encoder.*``);
strips both the label heads (``label_heads.*``) and the MLM
head (``mlm_head.*``) before serialization per FR-020. On load, the
prefix check fails immediately if any non-encoder key sneaked into the
saved file (``strict=True`` semantic from data-model.md, applied at the
prefix level because the live model still owns freshly-initialized
label and MLM heads that are intentionally not loaded).

A Phase B scorer checkpoint carries the whole sealed encoder, heads
included: :func:`require_sealed_encoder_entries` refuses one that lacks
any of its parts.

A card encoder is a sealed encoder or the price encoder. The two families are
told apart by the stored config, which carries ``n_pool_queries`` for a sealed
encoder only; that test lives here alone.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.domain.encoder_model import (
    LABEL_HEAD_NAMES,
    SealedEncoderConfig,
    SealedEncoderModel,
)

_ENCODER_PREFIXES: tuple[str, ...] = ("token_encoder.", "card_encoder.")
#: The training-only heads, kept in a Phase B scorer checkpoint's encoder:
#: each label head by its name, and the MLM head.
_HEAD_PREFIXES: tuple[str, ...] = (
    *(f"label_heads.{name}." for name in LABEL_HEAD_NAMES), "mlm_head.",
)
_LATEST_FILENAME: str = "latest.pt"
#: The config entry only a sealed encoder's stored config has.
_SEALED_ONLY_ENTRY = "n_pool_queries"


def _is_sealed(encoder_config: dict[str, Any]) -> bool:
    return _SEALED_ONLY_ENTRY in encoder_config


def _encoder_only_state_dict(model: SealedEncoderModel) -> dict[str, Any]:
    full = model.state_dict()
    return {
        key: value
        for key, value in full.items()
        if any(key.startswith(prefix) for prefix in _ENCODER_PREFIXES)
    }


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _check_encoder_keys(saved_state: dict[str, torch.Tensor], path: Path) -> None:
    unexpected = [
        key for key in saved_state
        if not any(key.startswith(prefix) for prefix in _ENCODER_PREFIXES)
    ]
    if not unexpected:
        return
    head = sorted(unexpected)[:5]
    extra = (
        f" (and {len(unexpected) - 5} more)"
        if len(unexpected) > 5 else ""
    )
    raise RuntimeError(
        f"Encoder checkpoint at {path} contains non-encoder keys "
        f"{head}{extra}. Per FR-020 the saved file must contain "
        f"only {sorted(_ENCODER_PREFIXES)} prefixes; "
        f"label_heads.* and mlm_head.* are filtered out at "
        f"save time."
    )


def require_sealed_encoder_entries(
    encoder_config: dict[str, Any], encoder_state: dict[str, Any], path: Path,
) -> None:
    """Raise :class:`MissingCheckpointEntry` naming every part of the sealed
    encoder (``token_encoder.*``, ``card_encoder.*``, each of the five
    ``label_heads.<name>.*``, ``mlm_head.*``) that the Phase B scorer
    checkpoint at ``path`` holds no weights for, so an encoder saved under
    other names is refused rather than loaded in part. A price encoder, told
    apart by its config having no ``n_pool_queries``, is not checked."""
    if not _is_sealed(encoder_config):
        return
    missing = [
        f"'{prefix}*'" for prefix in _ENCODER_PREFIXES + _HEAD_PREFIXES
        if not any(key.startswith(prefix) for key in encoder_state)
    ]
    if missing:
        raise MissingCheckpointEntry(
            f"Checkpoint {path} has no {', '.join(missing)} entries in its "
            "encoder_state_dict. Train the deck scorer again with `train-scorer`."
        )


def _prefixed_state(
    saved_state: dict[str, torch.Tensor], prefix: str,
) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix(prefix): value
        for key, value in saved_state.items()
        if key.startswith(prefix)
    }


@dataclass(frozen=True)
class SavedEncoder:
    """Where a sealed encoder was saved: the run's own file, and the
    ``latest`` copy beside it."""

    path: Path
    latest: Path


class SealedEncoderStore:
    """Save and load sealed encoder checkpoints in a training run directory."""

    def save_encoder(
        self,
        model: SealedEncoderModel,
        config: SealedEncoderConfig,
        output_dir: Path,
        *,
        version: str | None = None,
    ) -> SavedEncoder:
        """Write ``{version}.pt`` and overwrite ``latest.pt`` with a byte copy.

        The persisted payload has two keys:
        - ``model_state_dict``: filtered to ``token_encoder.*`` / ``card_encoder.*``
        - ``config``: ``dataclasses.asdict(config)`` for round-tripping
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        version = version or _timestamp()
        target = output_dir / f"{version}.pt"
        payload: dict[str, Any] = {
            "model_state_dict": _encoder_only_state_dict(model),
            "config": asdict(config),
        }
        torch.save(payload, target)

        latest = output_dir / _LATEST_FILENAME
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        shutil.copy2(target, latest)
        return SavedEncoder(target, latest)

    def load_encoder(
        self, path: Path,
    ) -> tuple[SealedEncoderModel, SealedEncoderConfig]:
        """Reconstruct ``(model, config)`` from a saved ``.pt``.

        Raises:
            FileNotFoundError: if ``path`` does not exist.
            RuntimeError: if the saved ``model_state_dict`` contains keys
                outside the encoder prefixes (e.g. a leaked label head)
                or is missing keys that the encoder children require.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Encoder file not found: {path}")
        raw = torch.load(path, map_location="cpu", weights_only=False)
        config = SealedEncoderConfig(**raw["config"])
        model = SealedEncoderModel(config)
        saved_state: dict[str, torch.Tensor] = raw["model_state_dict"]

        _check_encoder_keys(saved_state, path)

        token_state = _prefixed_state(saved_state, "token_encoder.")
        card_state = _prefixed_state(saved_state, "card_encoder.")
        model.token_encoder.load_state_dict(token_state, strict=True)
        model.card_encoder.load_state_dict(card_state, strict=True)
        return model, config


def build_card_encoder(encoder_config: dict[str, Any], encoder_state: dict[str, Any]) -> nn.Module:
    """The card encoder a Phase B scorer checkpoint carries, built from its
    stored config with its weights loaded: a sealed encoder with its heads, or
    the price encoder."""
    encoder: nn.Module
    if _is_sealed(encoder_config):
        encoder = SealedEncoderModel(SealedEncoderConfig(**encoder_config))
    else:
        from price_predictor.domain.entities import TransformerConfig
        from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel

        encoder = CardPriceTransformerModel(TransformerConfig(**encoder_config))
    encoder.load_state_dict(encoder_state)
    return encoder


def load_card_encoder(path: Path) -> nn.Module:
    """The card encoder an encoder checkpoint holds, a sealed encoder or the
    price encoder, with its weights loaded. Its ``config`` gives
    ``max_seq_len`` and ``pooled_dim`` for either family, so ``encode-cards``
    and ``train-scorer`` consume both without a separate flag (FR-027).
    """
    raw = torch.load(path, map_location="cpu", weights_only=False)
    config_dict = raw.get("config")
    if isinstance(config_dict, dict) and _is_sealed(config_dict):
        return SealedEncoderStore().load_encoder(path)[0]
    from price_predictor.infrastructure.transformer_store import load_model

    return load_model(path)[0]
