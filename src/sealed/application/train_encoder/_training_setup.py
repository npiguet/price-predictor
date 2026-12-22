"""What the ``train-encoder`` epoch loop runs on, built once after the split:
the tokenized corpus, the model, the datasets and loaders, the optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.utils.data import DataLoader

from price_predictor.infrastructure.tokenizer_store import (
    load_tokenizer,
    load_vocabulary,
)
from sealed.application.train_encoder._batches import (
    _LengthBucketBatchSampler,
    _pad_collate,
    _tokenize_corpus,
    _WinnabilityDataset,
)
from sealed.application.train_encoder._mlm import MlmMaskSpec, _resolve_special_token_ids
from sealed.application.train_encoder._training_common import _log
from sealed.application.train_encoder._training_loop import (
    _make_optimizer,
    _select_device,
    _Stepper,
    _TrainContext,
)
from sealed.application.winnability_labels import WinnabilityLabelTable
from sealed.domain.encoder_model import SealedEncoderConfig, SealedEncoderModel
from sealed.infrastructure.card_files import ConvertedCards

if TYPE_CHECKING:
    from sealed.application.train_encoder._run import TrainEncoderConfig


@dataclass(frozen=True)
class CardSplit:
    """The card-disjoint train and validation name lists, each sorted."""

    training: list[str]
    validation: list[str]


@dataclass
class _TrainingSetup:
    """Everything the epoch loop needs, built once after the training/validation split."""

    model: SealedEncoderModel
    encoder_config: SealedEncoderConfig
    training_loader: DataLoader
    validation_loader: DataLoader
    stepper: _Stepper
    ctx: _TrainContext


def _build_training_setup(
    config: TrainEncoderConfig,
    labels: WinnabilityLabelTable,
    split: CardSplit,
    locator: ConvertedCards,
) -> _TrainingSetup:
    """Tokenize the corpus once, build the model + datasets + loaders +
    optimizer for the epoch loop. ``max_seq_len`` (the position-embedding
    table size, FR-022) falls out of the one-time tokenization.
    """
    tokenizer = load_tokenizer(config.vocab_path)
    vocab = load_vocabulary(config.vocab_path)
    mask_token_id, special_token_ids = _resolve_special_token_ids(vocab)

    tokenized_by_name, max_seq_len = _tokenize_corpus(labels, tokenizer, locator)
    _log(f"Tokenized {len(tokenized_by_name)} card(s); max_seq_len = {max_seq_len}")

    encoder_config = SealedEncoderConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=config.d_model,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        ff_dim=config.ff_dim,
        max_seq_len=max_seq_len,
        dropout=config.dropout,
        n_pool_queries=config.n_pool_queries,
        pool_mode=config.pool_mode,
    )

    torch.manual_seed(config.random_seed)
    model = SealedEncoderModel(encoder_config)
    device = _select_device()
    model.to(device)
    _log(f"Sealed encoder on {device}")

    training_ds = _WinnabilityDataset(split.training, labels, tokenized_by_name)
    validation_ds = _WinnabilityDataset(split.validation, labels, tokenized_by_name)
    training_loader = DataLoader(
        training_ds,
        batch_sampler=_LengthBucketBatchSampler(
            training_ds.lengths, config.batch_size, shuffle=True,
        ),
        collate_fn=_pad_collate,
    )
    validation_loader = DataLoader(
        validation_ds,
        batch_sampler=_LengthBucketBatchSampler(
            validation_ds.lengths, config.batch_size, shuffle=False,
        ),
        collate_fn=_pad_collate,
    )

    total_steps = max(1, config.epochs * len(training_loader))
    optimizer, scheduler = _make_optimizer(model, config.lr, total_steps)

    ctx = _TrainContext(
        mlm_weight=config.mlm_weight,
        mlm_mask=MlmMaskSpec(
            mask_prob=config.mlm_mask_prob,
            mask_token_id=mask_token_id,
            special_token_ids=special_token_ids,
        ),
        device=device,
    )
    return _TrainingSetup(
        model, encoder_config, training_loader, validation_loader,
        _Stepper(optimizer, scheduler), ctx,
    )
