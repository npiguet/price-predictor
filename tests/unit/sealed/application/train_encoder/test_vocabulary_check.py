"""``train-encoder`` refuses, exit 2, a vocabulary it cannot train with."""

from __future__ import annotations

from pathlib import Path

import pytest

from sealed.application.train_encoder import PreFlightError, TrainEncoderConfig
from sealed.application.train_encoder._run import _check_vocabulary


def _config(vocab_path: Path) -> TrainEncoderConfig:
    root = vocab_path.parent
    return TrainEncoderConfig(
        cards_played_path=root / "cards-played.txt", cards_folder=root / "cards",
        vocab_path=vocab_path, model_output_dir=root / "models",
        winnability_labels_path=root / "labels.csv",
    )


@pytest.mark.parametrize(("tokens", "message"), [
    (None, "Vocabulary file not found"),
    (["[PAD]", "[UNK]", "cardname"], r"missing the reserved '\[MASK\]' token"),
])
def test_an_unusable_vocabulary_is_refused(tmp_path, tokens, message):
    vocab_path = tmp_path / "vocab.txt"
    if tokens is not None:
        vocab_path.write_text("\n".join(tokens), encoding="utf-8")

    with pytest.raises(PreFlightError, match=message) as refused:
        _check_vocabulary(_config(vocab_path))

    assert refused.value.exit_code == 2


def test_a_vocabulary_with_the_mask_token_passes(tmp_path):
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("[PAD]\n[UNK]\ncardname\n[MASK]", encoding="utf-8")

    _check_vocabulary(_config(vocab_path))
