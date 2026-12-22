"""Tests for TransformerStore (save/load .pt artifacts)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from price_predictor.domain.price_model import TransformerConfig
from price_predictor.infrastructure.price_transformer._model import CardPriceTransformerModel
from price_predictor.infrastructure.price_transformer._store import (
    load_model,
    load_versioned_model,
    save_model,
)
from run_files.torch_checkpoint import save_checkpoint


def _make_config(**overrides) -> TransformerConfig:
    defaults = dict(
        d_model=128, n_layers=4, n_heads=4, ff_dim=512,
        max_seq_len=64, vocab_size=30522, dropout=0.1,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


class TestTransformerStore:
    def test_save_creates_versioned_and_latest_files(self, tmp_path: Path):
        config = _make_config()
        model = CardPriceTransformerModel(config)
        version, model_path = save_model(model, config, tmp_path)
        assert model_path.exists()
        assert model_path.name == f"{version}.pt"
        assert (tmp_path / "latest.pt").exists()

    def test_load_returns_model_and_config(self, tmp_path: Path):
        config = _make_config()
        model = CardPriceTransformerModel(config)
        save_model(model, config, tmp_path)
        loaded_model, loaded_config = load_model(tmp_path)
        assert isinstance(loaded_model, CardPriceTransformerModel)
        assert isinstance(loaded_config, TransformerConfig)

    def test_roundtrip_preserves_config(self, tmp_path: Path):
        config = _make_config(d_model=64, n_heads=2, max_seq_len=32)
        model = CardPriceTransformerModel(config)
        save_model(model, config, tmp_path)
        _, loaded_config = load_model(tmp_path)
        assert loaded_config.d_model == 64
        assert loaded_config.n_heads == 2
        assert loaded_config.max_seq_len == 32
        assert loaded_config.n_layers == config.n_layers
        assert loaded_config.ff_dim == config.ff_dim
        assert loaded_config.vocab_size == config.vocab_size
        assert loaded_config.dropout == config.dropout
        assert loaded_config.meta_dim == config.meta_dim

    def test_roundtrip_preserves_weights(self, tmp_path: Path):
        config = _make_config()
        model = CardPriceTransformerModel(config)
        model.eval()
        input_ids = torch.randint(0, config.vocab_size, (1, config.max_seq_len))
        mask = torch.ones(1, config.max_seq_len)
        printing_data_vector = torch.zeros(1, config.meta_dim)
        with torch.no_grad():
            original_output = model(input_ids, mask, printing_data_vector)
        save_model(model, config, tmp_path)
        loaded_model, _ = load_model(tmp_path)
        loaded_model.eval()
        with torch.no_grad():
            loaded_output = loaded_model(input_ids, mask, printing_data_vector)
        assert torch.allclose(original_output, loaded_output)

    def test_load_missing_file_raises_error(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path)

    def test_the_latest_copy_names_the_version_it_was_saved_under(self, tmp_path: Path):
        config = _make_config(n_layers=1)
        version, _ = save_model(CardPriceTransformerModel(config), config, tmp_path)
        assert load_versioned_model(tmp_path)[2] == version

    def test_a_file_without_a_version_is_named_after_its_directory(self, tmp_path: Path):
        config = _make_config(n_layers=1)
        model_dir = tmp_path / "price-run"
        model_dir.mkdir()
        state = CardPriceTransformerModel(config).state_dict()
        save_checkpoint(model_dir / "latest.pt", {"state_dict": state}, config)
        assert load_versioned_model(model_dir)[2] == "price-run"
