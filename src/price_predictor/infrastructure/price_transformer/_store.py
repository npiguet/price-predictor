"""Save and load transformer model artifacts (.pt files)."""

from __future__ import annotations

import shutil
from pathlib import Path

from price_predictor.domain.price_model import TransformerConfig
from price_predictor.infrastructure.price_transformer._model import CardPriceTransformerModel
from price_predictor.infrastructure.sklearn_model_files import generate_model_version
from run_files.torch_checkpoint import load_checkpoint, save_checkpoint


def save_model(
    model: CardPriceTransformerModel,
    config: TransformerConfig,
    output_dir: Path,
    version: str | None = None,
) -> tuple[str, Path]:
    """Save the model's state_dict, config and version to output_dir/<version>.pt
    and latest.pt.

    Returns (version, model_path) tuple.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if version is None:
        version = generate_model_version()

    model_path = output_dir / f"{version}.pt"
    save_checkpoint(
        model_path,
        {"state_dict": model.state_dict(), "model_version": version},
        config,
    )

    # Update latest copy
    latest_path = output_dir / "latest.pt"
    if latest_path.exists() or latest_path.is_symlink():
        latest_path.unlink()
    shutil.copy2(model_path, latest_path)

    return version, model_path


def load_model(model_dir: Path) -> tuple[CardPriceTransformerModel, TransformerConfig]:
    """:func:`load_versioned_model` without the version, for a caller that runs
    the network and names no price."""
    model, config, _version = load_versioned_model(model_dir)
    return model, config


def load_versioned_model(
    model_dir: Path,
) -> tuple[CardPriceTransformerModel, TransformerConfig, str]:
    """The model of ``model_dir``'s ``latest.pt``, or of the ``.pt`` file
    itself, its configuration and its model version: the directory's name when
    the file records none.

    Raises FileNotFoundError if the file does not exist.
    """
    model_dir = Path(model_dir)
    model_path = model_dir if model_dir.suffix == ".pt" else model_dir / "latest.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    payload, config = load_checkpoint(model_path, TransformerConfig, weights_only=True)
    model = CardPriceTransformerModel(config)
    model.load_state_dict(payload["state_dict"])
    return model, config, payload.get("model_version") or model_dir.name or "transformer"
