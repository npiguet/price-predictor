"""What one ``train-scorer`` run's epochs read: the model, the optimizer,
the loaders, the run's checkpoint files and, in Phase B, the encoder with its
tokenizer and the reference batch the embedding drift is measured on."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from price_predictor.domain.tokenizer import MtgTokenizer
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import RunCheckpoints
from sealed.infrastructure.scorer_training_examples import EmbeddingTable


@dataclass
class ReferenceBatch:
    """The fixed set of unique cards from Phase B step 0 used for the
    ``embedding_drift`` metric (Decision §5, FR-012)."""

    card_indices: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    step0_pooled_vectors: torch.Tensor


@dataclass
class _TrainingContext:
    model: DeckScorer
    optimizer: torch.optim.Optimizer
    embedding_table: EmbeddingTable
    training_loader: DataLoader
    validation_loader: DataLoader
    checkpoints: RunCheckpoints
    start_epoch: int
    best_scorer_accuracy: float
    device: torch.device
    encoder: torch.nn.Module | None = None
    tokenizer: MtgTokenizer | None = None
    card_token_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
    locator: ConvertedCards | None = None
    idx_to_name: Sequence[str] | None = None
    reference_batch: ReferenceBatch | None = None
    max_seq_len: int | None = None
    encoder_chunk_size: int = 128
    max_grad_norm: float = 100.0
    margin_weighting: str = "none"
