"""The Phase B encoder of ``train-scorer``: the one a resumed checkpoint
carries or the one ``--encoder-checkpoint`` holds (a sealed or a price
encoder), its tokenizer, and the check that its text width matches the stored
card embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from price_predictor.domain.tokenizer import MtgTokenizer
from sealed.application.train_scorer._resume import ResumeState
from sealed.domain.card_embedding_layout import FEATURE_COUNT
from sealed.infrastructure.checkpoints import load_card_encoder

if TYPE_CHECKING:
    from sealed.application.train_scorer._run import TrainScorerConfig


def _check_encoder_width(
    encoder: torch.nn.Module, embedding_dim: int, embeddings_dir: Path,
) -> None:
    """Phase B: raise if the encoder's pooled card vector width doesn't match the
    pooled-vector slice of the stored ``.npz`` card embeddings the scorer was tuned on —
    typically because ``--encoder-checkpoint`` points at a different encoder
    than the one that produced them. Both encoder configs expose
    ``pooled_dim`` (``d_model`` for ``--pool-mode attn``, else ``2 * d_model``)."""
    enc_width = encoder.config.pooled_dim  # type: ignore[attr-defined]
    pooled_width = embedding_dim - FEATURE_COUNT
    if enc_width != pooled_width:
        raise ValueError(
            f"Phase B encoder produces a {enc_width}-wide pooled card vector, but the "
            f"stored card embeddings under {embeddings_dir} have a "
            f"{pooled_width}-wide pooled card vector "
            f"slice ({embedding_dim}-wide total). Pass --encoder-checkpoint for "
            "the encoder that produced them, or re-run `sealed encode-cards` "
            "with this encoder."
        )


def _build_phase_b_encoder(
    config: TrainScorerConfig, resume: ResumeState,
) -> tuple[torch.nn.Module, MtgTokenizer, int]:
    """Construct the Phase B encoder + tokenizer + max-seq-len.

    On `--resume <phaseB>.pt`, the resumed checkpoint is self-contained — the
    encoder is the one it carries, no dependency on the encoder file at
    `config.encoder_checkpoint` being unchanged. Otherwise (`--scorer-checkpoint`
    starting checkpoint), the encoder comes from `config.encoder_checkpoint`.
    """
    from price_predictor.infrastructure.tokenizer_store import load_tokenizer

    assert config.encoder_checkpoint is not None  # Phase B always names its encoder
    encoder = resume.resumed.card_encoder if resume.resumed is not None else None
    if encoder is None:
        encoder = load_card_encoder(config.encoder_checkpoint)
    vocab_path = config.encoder_checkpoint.parent / "vocab.txt"
    tokenizer = load_tokenizer(vocab_path)
    return encoder, tokenizer, encoder.config.max_seq_len  # type: ignore[union-attr,return-value]
