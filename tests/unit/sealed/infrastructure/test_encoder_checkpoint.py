"""Unit tests for ``SealedEncoderStore`` save/load round-tripping and for
``load_card_encoder``, which reads either encoder family."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from sealed.domain.encoder_model import SealedEncoderConfig, SealedEncoderModel
from sealed.infrastructure.checkpoints import SealedEncoderStore, load_card_encoder


def _config() -> SealedEncoderConfig:
    return SealedEncoderConfig(
        vocab_size=64,
        d_model=16,
        n_layers=2,
        n_heads=2,
        ff_dim=32,
        max_seq_len=8,
        dropout=0.1,
        n_pool_queries=2,
    )


def _ids_mask(batch: int, seq_len: int, vocab: int):
    ids = torch.randint(low=2, high=vocab, size=(batch, seq_len))
    mask = torch.ones(batch, seq_len, dtype=torch.long)
    return ids, mask


class TestSaveLoadRoundTrip:
    def test_load_reconstructs_identical_encode_output(self, tmp_path: Path):
        cfg = _config()
        torch.manual_seed(7)
        model = SealedEncoderModel(cfg)
        model.eval()

        store = SealedEncoderStore()
        saved = store.save_encoder(model, cfg, tmp_path, version="v1")
        assert saved.path == tmp_path / "v1.pt"

        loaded_model, loaded_cfg = store.load_encoder(saved.path)
        loaded_model.eval()
        assert loaded_cfg == cfg

        ids, mask = _ids_mask(2, cfg.max_seq_len, cfg.vocab_size)
        before = model.encode(ids, mask)
        after = loaded_model.encode(ids, mask)
        assert torch.allclose(before, after, atol=1e-6)

    def test_saved_state_dict_excludes_label_heads_and_mlm_head(
        self, tmp_path: Path,
    ):
        cfg = _config()
        store = SealedEncoderStore()
        # Use a freshly-initialized model so every head module has weights
        # in the live state_dict; the save filter must drop them.
        live = SealedEncoderModel(cfg)
        live_keys = set(live.state_dict().keys())
        assert any(k.startswith("label_heads.") for k in live_keys)
        assert any(k.startswith("mlm_head.") for k in live_keys)

        store.save_encoder(live, cfg, tmp_path, version="v2")
        payload = torch.load(tmp_path / "v2.pt", weights_only=False)
        saved_keys = list(payload["model_state_dict"].keys())
        assert saved_keys, "saved state dict must not be empty"
        assert all(
            k.startswith("token_encoder.") or k.startswith("card_encoder.")
            for k in saved_keys
        )
        assert not any(k.startswith("label_heads.") for k in saved_keys)
        assert not any(k.startswith("mlm_head.") for k in saved_keys)

    def test_latest_pt_is_byte_for_byte_copy(self, tmp_path: Path):
        cfg = _config()
        store = SealedEncoderStore()
        saved = store.save_encoder(SealedEncoderModel(cfg), cfg, tmp_path, version="v3")
        assert saved.latest == tmp_path / "latest.pt"
        assert saved.path.read_bytes() == saved.latest.read_bytes()


def _saved_with_extra_key(tmp_path: Path, key: str, shape: tuple[int, int]) -> Path:
    """An encoder checkpoint re-saved with the non-encoder weight ``key`` sneaked in."""
    cfg = _config()
    ckpt = SealedEncoderStore().save_encoder(
        SealedEncoderModel(cfg), cfg, tmp_path, version="tampered",
    ).path
    raw = torch.load(ckpt, weights_only=False)
    raw["model_state_dict"][key] = torch.zeros(*shape)
    raw["config"] = asdict(cfg)
    torch.save(raw, ckpt)
    return ckpt


class TestLoadStrictness:
    @pytest.mark.parametrize(("key", "shape"), [
        ("label_heads.play_score.0.weight", (1, 2 * _config().d_model)),
        ("mlm_head.weight", (_config().vocab_size, _config().d_model)),
    ], ids=["extra_label_head_key", "extra_mlm_head_key"])
    def test_raises_on_extra_head_key(self, tmp_path: Path, key, shape):
        ckpt = _saved_with_extra_key(tmp_path, key, shape)

        with pytest.raises(RuntimeError, match="non-encoder keys"):
            SealedEncoderStore().load_encoder(ckpt)

    def test_raises_on_missing_file(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            SealedEncoderStore().load_encoder(tmp_path / "nope.pt")


class TestLoadCardEncoder:
    """One reader for both encoder families: the model, whose ``config``
    answers ``max_seq_len`` and ``pooled_dim`` for either."""

    def test_a_sealed_encoder_file_reads_as_a_sealed_encoder(self, tmp_path: Path):
        cfg = _config()
        saved = SealedEncoderStore().save_encoder(SealedEncoderModel(cfg), cfg, tmp_path)

        encoder = load_card_encoder(saved.latest)

        assert isinstance(encoder, SealedEncoderModel)
        assert encoder.config == cfg
        assert (encoder.config.max_seq_len, encoder.config.pooled_dim) == (8, cfg.pooled_dim)

    def test_a_price_encoder_file_reads_as_a_price_encoder(self, tmp_path: Path):
        from price_predictor.domain.entities import TransformerConfig
        from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel
        from price_predictor.infrastructure.transformer_store import save_model

        cfg = TransformerConfig(
            d_model=16, n_layers=1, n_heads=2, ff_dim=32, max_seq_len=8, vocab_size=64,
            dropout=0.0,
        )
        save_model(CardPriceTransformerModel(cfg), cfg, tmp_path, version="v1")

        encoder = load_card_encoder(tmp_path / "latest.pt")

        assert isinstance(encoder, CardPriceTransformerModel)
        assert encoder.config == cfg
        assert (encoder.config.max_seq_len, encoder.config.pooled_dim) == (8, cfg.pooled_dim)
