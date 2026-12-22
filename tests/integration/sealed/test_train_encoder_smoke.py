"""End-to-end smoke test for ``train-encoder`` against fixture data.

Runs a few epochs on a tiny synthetic corpus + tiny vocab + the fixture
``cards-played.sample.txt``. Asserts that ``latest.pt`` round-trips
through ``load_card_encoder``, that the saved file
contains no head/MLM keys (FR-020), and that the
``winnability-labels.txt`` schema is in place.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from price_predictor.infrastructure.tokenizer_store import save_vocabulary
from sealed.application.train_encoder import TrainEncoderConfig, train_encoder
from sealed.domain.encoder_model import SealedEncoderModel
from sealed.infrastructure.checkpoints import load_card_encoder

_FIXTURE_DIR = Path(__file__).parent.parent.parent / "fixtures"
_CARDS_PLAYED_FIXTURE = _FIXTURE_DIR / "sealed" / "cards-played.sample.txt"
_CONVERTED_DIR = _FIXTURE_DIR / "converted_cards_training"


def _ensure_letter_layout(dst: Path) -> None:
    """Copy the flat fixture corpus into the letter-keyed layout
    expected by ``ConvertedCards``."""
    dst.mkdir(parents=True, exist_ok=True)
    for src_file in _CONVERTED_DIR.glob("*.txt"):
        if not src_file.name.endswith(".txt"):
            continue
        letter = src_file.stem[0]
        target_dir = dst / letter
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target_dir / src_file.name)


def _build_minimal_vocab(vocab_path: Path) -> None:
    """Seed enough tokens to cover the fixture corpus (including [MASK])."""
    tokens = [
        "[PAD]", "[UNK]", "cardname", "[MASK]",
        "name", "mana", "cost", "types", "spell", "type",
        "creature", "instant", "sorcery", "artifact", "enchantment",
        "land", "planeswalker", "deals", "damage", "to", "any",
        "target", "draw", "card", "destroy", "flying", "vigilance",
        "first_strike", "p", "t", "none", "trample", "haste",
        "{r}", "{u}", "{b}", "{g}", "{w}", "{c}", "{1}", "{2}", "{3}",
        "{r}{r}", "{u}{u}", "{b}{b}", "{g}{g}", "{w}{w}",
    ]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    save_vocabulary(vocab, vocab_path)


@pytest.mark.integration
def test_train_encoder_smoke(tmp_path: Path, capsys):
    cards_folder = tmp_path / "cardsfolder"
    _ensure_letter_layout(cards_folder)

    vocab_path = tmp_path / "models" / "sealed" / "encoder" / "vocab.txt"
    _build_minimal_vocab(vocab_path)

    model_output = tmp_path / "models" / "sealed" / "encoder"

    cwd_before = Path.cwd()
    os.chdir(tmp_path)
    try:
        config = TrainEncoderConfig(
            cards_played_path=_CARDS_PLAYED_FIXTURE,
            cards_folder=cards_folder,
            vocab_path=vocab_path,
            model_output_dir=model_output,
            winnability_labels_path=model_output / "winnability-labels.txt",
            batch_size=4,
            epochs=3,
            lr=1e-3,
            patience=5,
            n_layers=2,
            n_heads=2,
            n_pool_queries=2,
            shrinkage_k=20.0,
        )
        train_encoder(config)

        # Per-epoch log lines carry the loss decomposition plus the
        # human-readable diagnostics: MLM perplexity, top-1 masked-token
        # accuracy, and the per-head pred-vs-target correlations.
        log = capsys.readouterr().out
        assert "reg=" in log and "mlm=" in log
        assert "ppl=" in log
        assert "acc=" in log
        assert "validation corr (pred vs target):" in log
        # per-epoch debug probe: regression-vs-MLM gradient pull on the trunk
        assert "trunk grad norm @1st batch:" in log

        latest = model_output / "latest.pt"
        assert latest.exists(), "latest.pt must exist after training"

        # Saved file: encoder children only.
        import torch
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        prefixes = {k.split(".", 1)[0] for k in payload["model_state_dict"]}
        assert prefixes == {"token_encoder", "card_encoder"}

        # No source-checkpoint field — guard against a future regression
        # where train-encoder silently loads weights instead of training
        # from random init (FR-016).
        assert "init_from" not in payload
        assert "source_checkpoint" not in payload

        loaded_cfg = load_card_encoder(latest, SealedEncoderModel).config
        assert loaded_cfg.n_layers == 2
        assert loaded_cfg.n_pool_queries == 2

        winnability_labels = model_output / "winnability-labels.txt"
        assert winnability_labels.exists(), "winnability-labels.txt must be written"
        rows = winnability_labels.read_text(encoding="utf-8").splitlines()
        assert len(rows) >= 2  # header + at least one card
        # Header schema (23 columns: 1 + 4 + 9×2).
        header = rows[0]
        assert header.startswith("card_name;wins_when_played;")
        assert "shrunk_color_lift_G" in header
        assert len(header.split(";")) == 23
    finally:
        os.chdir(cwd_before)
