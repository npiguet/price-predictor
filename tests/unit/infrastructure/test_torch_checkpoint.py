"""Tests for the shared checkpoint loader: a config stored as anything but a
dict is refused by name, and the refusal ends a command with exit 2."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from price_predictor.domain.entities import TransformerConfig
from price_predictor.infrastructure.torch_checkpoint import (
    MissingCheckpointEntry,
    exit_2_on_missing_entry,
    load_checkpoint,
    save_checkpoint,
)
from price_predictor.infrastructure.transformer_store import load_model


def _config() -> TransformerConfig:
    return TransformerConfig(
        d_model=16, n_layers=1, n_heads=2, ff_dim=32,
        max_seq_len=8, vocab_size=50, dropout=0.0,
    )


def _save_dataclass_config(path: Path) -> None:
    torch.save({"state_dict": {}, "config": _config()}, path)


def test_round_trip_returns_the_config(tmp_path: Path):
    path = tmp_path / "model.pt"
    save_checkpoint(path, {"state_dict": {}}, _config())
    payload, config = load_checkpoint(path, TransformerConfig)
    assert config == _config()
    assert payload == {"state_dict": {}}


def test_config_object_is_refused_by_name(tmp_path: Path):
    path = tmp_path / "model.pt"
    _save_dataclass_config(path)
    with pytest.raises(
        MissingCheckpointEntry,
        match=r"'config' entry as a TransformerConfig, not a dict of TransformerConfig fields",
    ):
        load_checkpoint(path, TransformerConfig, weights_only=False)


def test_weights_only_load_refuses_a_pickled_object_by_name(tmp_path: Path):
    path = tmp_path / "model.pt"
    _save_dataclass_config(path)
    with pytest.raises(MissingCheckpointEntry, match="holds an object a weights-only load refuses"):
        load_model(path)


def test_checkpoint_without_config_is_refused_by_name(tmp_path: Path):
    path = tmp_path / "model.pt"
    torch.save({"state_dict": {}}, path)
    with pytest.raises(MissingCheckpointEntry, match="has no 'config' entry"):
        load_checkpoint(path, TransformerConfig)


def test_refusal_exits_2_with_the_message(tmp_path: Path, capsys):
    path = tmp_path / "model.pt"
    _save_dataclass_config(path)
    with pytest.raises(SystemExit) as exit_info, exit_2_on_missing_entry():
        load_model(path)
    assert exit_info.value.code == 2
    assert f"Error: Checkpoint {path}" in capsys.readouterr().err
