"""Train transformer use case: tokenize cards, train model, save artifact."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from price_predictor.application.converted_card_dataset import load_training_samples
from price_predictor.application.training_sample import TrainingSample
from price_predictor.domain.entities import TransformerConfig
from price_predictor.domain.price_buckets import SAMPLING_BUCKETS
from price_predictor.domain.tokenizer import MtgTokenizer
from price_predictor.infrastructure.mtgjson_loader import build_printing_data_map
from price_predictor.infrastructure.tokenizer_store import load_tokenizer
from price_predictor.infrastructure.transformer_dataset import TransformerTrainingDataset
from price_predictor.infrastructure.transformer_model import CardPriceTransformerModel
from price_predictor.infrastructure.transformer_store import save_model

logger = logging.getLogger(__name__)


@dataclass
class TransformerTrainResult:
    """Result of a transformer training run."""

    model_path: Path
    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    final_epoch: int
    card_count: int
    cards_skipped: int
    price_range_min_eur: float
    price_range_max_eur: float
    max_seq_len: int


def analyze_sequence_lengths(card_texts: list[str], tokenizer: MtgTokenizer) -> tuple[int, dict]:
    """Analyze token length distribution and compute max_seq_len.

    Returns (max_seq_len, stats_dict) where max_seq_len is the maximum token
    length across all cards, rounded up to the nearest multiple of 8, clamped
    to a minimum of 64. This ensures zero truncation — every card is fully
    represented.
    """
    lengths = [len(tokenizer.tokenize(text)) for text in card_texts]

    p95 = int(np.percentile(lengths, 95))
    p99 = int(np.percentile(lengths, 99))
    max_len = max(lengths)

    # Use full max so no cards are truncated; round up to multiple of 8
    max_seq_len = math.ceil(max_len / 8) * 8
    max_seq_len = max(max_seq_len, 64)

    stats = {
        "p95": p95,
        "p99": p99,
        "max": max_len,
    }
    return max_seq_len, stats


def _make_weighted_sampler(prices: list[float], exponent: float = 0.5) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler that upsamples expensive cards.

    weight_i = 1 / (bucket_count_i ^ exponent)

    exponent=0.0  — uniform (no oversampling, cheap cards dominate)
    exponent=0.5  — sqrt weighting (~17× oversample expensive vs cheap) [default]
    exponent=1.0  — full inverse weighting (~260× oversample, too aggressive)

    Without any weighting, ~90% of cards are <€2 so the model never learns what
    makes a card expensive. Full inverse overcorrects and makes cheap cards wrong.
    Square-root weighting is the standard compromise.
    """
    buckets = [SAMPLING_BUCKETS.index_for(p) for p in prices]
    bucket_counts = [0] * len(SAMPLING_BUCKETS)
    for b in buckets:
        bucket_counts[b] += 1
    weights = [1.0 / (bucket_counts[b] ** exponent) for b in buckets]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _batch_to_device(batch: dict, device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["target"].to(device),
        batch["printing_data_vector"].to(device),
    )


class _EpochRunner:
    """Runs whole epochs of one model under one loss function on one device."""

    def __init__(
        self,
        model: CardPriceTransformerModel,
        loss_fn: torch.nn.Module,
        device: torch.device,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.device = device

    def _loss(self, batch: dict) -> torch.Tensor:
        input_ids, attention_mask, targets, printing_data_vector = _batch_to_device(
            batch, self.device,
        )
        predictions = self.model(input_ids, attention_mask, printing_data_vector)
        return self.loss_fn(predictions, targets)

    def train(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> float:
        """Run one training epoch and return the mean batch loss."""
        self.model.train(True)
        losses: list[float] = []
        for batch in loader:
            loss = self._loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            losses.append(loss.item())
        return sum(losses) / len(losses)

    def evaluate(self, loader: DataLoader) -> float:
        """Run one evaluation epoch (no grad, no optimizer) and return the mean batch loss."""
        self.model.train(False)
        with torch.no_grad():
            losses = [self._loss(batch).item() for batch in loader]
        return sum(losses) / len(losses)


class _BestCheckpoint:
    """Tracks the lowest validation_loss seen and the model weights at that epoch."""

    def __init__(self) -> None:
        self.best_validation_loss: float = float("inf")
        self.best_epoch: int = 0
        self._state_dict: dict[str, torch.Tensor] | None = None

    def update(self, epoch: int, validation_loss: float, model: torch.nn.Module) -> bool:
        """Snapshot model weights when validation_loss improves. Returns True on new best."""
        if validation_loss >= self.best_validation_loss:
            return False
        self.best_validation_loss = validation_loss
        self.best_epoch = epoch
        self._state_dict = {
            k: v.cpu().clone() for k, v in model.state_dict().items()
        }
        return True

    def restore(self, model: torch.nn.Module) -> None:
        """Reload the best snapshot into the model (no-op if never updated)."""
        if self._state_dict is not None:
            model.load_state_dict(self._state_dict)


@dataclass(frozen=True)
class TransformerTrainingInputs:
    """Where a training run reads its cards, card prices, printing data and vocabulary."""

    output_dir: Path
    prices_path: Path
    printings_path: Path
    vocab_path: Path = Path("models/transformer/vocab.txt")


@dataclass(frozen=True)
class TransformerTrainingSettings:
    """How a training run batches, samples, schedules and stops."""

    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-4
    patience: int = 5
    random_seed: int = 42
    sampler_exponent: float = 1.0


@dataclass(frozen=True)
class TransformerArchitecture:
    """The price transformer's tunable shape, dropout and price transform; the
    sequence length and vocabulary size come from the data."""

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_dim: int = 512
    dropout: float = 0.1
    log_offset: float = 2.0

    def config(self, max_seq_len: int, vocab_size: int) -> TransformerConfig:
        """The model configuration for this architecture over the given data."""
        return TransformerConfig(
            d_model=self.d_model, n_layers=self.n_layers, n_heads=self.n_heads,
            ff_dim=self.ff_dim, max_seq_len=max_seq_len, vocab_size=vocab_size,
            dropout=self.dropout, log_offset=self.log_offset,
        )


@dataclass(frozen=True)
class _Loaders:
    train: DataLoader
    validation: DataLoader


@dataclass(frozen=True)
class _TrainOutcome:
    """How the training loop ended: its best epoch, and whether it stopped early."""

    best_epoch: int
    best_validation_loss: float
    stopped_early: bool
    final_epoch: int
    epochs: int


_WARMUP_EPOCHS = 2


def _warmup_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """A learning rate that rises linearly over the warmup steps, then holds."""

    def lr_lambda(step: int) -> float:
        return step / max(warmup_steps, 1) if step < warmup_steps else 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class _Patience:
    """Counts the epochs since the validation loss last improved."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.epochs_without_improvement = 0

    def exhausted(self, improved: bool) -> bool:
        """Record one epoch; True once *patience* epochs in a row did not improve."""
        self.epochs_without_improvement = 0 if improved else self.epochs_without_improvement + 1
        return self.epochs_without_improvement >= self.patience


def _train_loop(
    model: CardPriceTransformerModel,
    loaders: _Loaders,
    device: torch.device,
    settings: TransformerTrainingSettings,
) -> _TrainOutcome:
    """Run the training loop with early stopping, leaving the best epoch's weights
    in the model."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)
    scheduler = _warmup_scheduler(optimizer, _WARMUP_EPOCHS * len(loaders.train))
    runner = _EpochRunner(model, torch.nn.HuberLoss(delta=1.0), device)
    best = _BestCheckpoint()
    patience = _Patience(settings.patience)
    epochs = settings.epochs

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss = runner.train(loaders.train, optimizer, scheduler)
        validation_loss = runner.evaluate(loaders.validation)
        elapsed = time.perf_counter() - epoch_start

        print(
            f"Epoch {epoch}/{epochs} — "
            f"train_loss: {train_loss:.3f}, validation_loss: {validation_loss:.3f}, "
            f"{elapsed:.1f}s"
        )

        if patience.exhausted(best.update(epoch, validation_loss, model)):
            print(f"Early stopping triggered at epoch {epoch}")
            best.restore(model)
            return _TrainOutcome(best.best_epoch, best.best_validation_loss, True, epoch, epochs)

    best.restore(model)
    return _TrainOutcome(best.best_epoch, best.best_validation_loss, False, epochs, epochs)


@dataclass
class _LoadedSamples:
    samples: list[TrainingSample]
    cards_skipped: int


def _load_samples(
    output_dir: Path, prices_path: Path, printings_path: Path
) -> _LoadedSamples:
    """Resolve cards against card prices + printing data and report skip count."""
    printing_data_map, price_map = build_printing_data_map(printings_path, prices_path)
    txt_file_count = len(list(output_dir.rglob("*.txt")))
    samples = load_training_samples(output_dir, price_map, printing_data_map)
    logger.info("Matched %d cards to texts and prices", len(samples))

    if len(samples) < 5:
        raise ValueError(
            f"Insufficient training data: only {len(samples)} matched cards. Need at least 5."
        )

    return _LoadedSamples(samples=samples, cards_skipped=txt_file_count - len(samples))


def _build_dataset(
    samples: list[TrainingSample],
    max_seq_len: int,
    tokenizer: MtgTokenizer,
    log_offset: float,
) -> TransformerTrainingDataset:
    """Build a TransformerTrainingDataset from a list of TrainingSamples."""
    return TransformerTrainingDataset(
        samples,
        max_seq_len=max_seq_len,
        tokenizer=tokenizer,
        log_offset=log_offset,
    )


def _build_loaders(
    samples: list[TrainingSample],
    tokenizer: MtgTokenizer,
    config: TransformerConfig,
    settings: TransformerTrainingSettings,
) -> _Loaders:
    """Stratified split + oversampled train loader + plain validation loader."""
    buckets_all = [SAMPLING_BUCKETS.index_for(s.price_eur) for s in samples]
    train_data, validation_data = train_test_split(
        samples, test_size=0.2, random_state=settings.random_seed, stratify=buckets_all,
    )
    logger.info("Split: %d train, %d validation", len(train_data), len(validation_data))

    max_seq_len, log_offset = config.max_seq_len, config.log_offset
    train_dataset = _build_dataset(train_data, max_seq_len, tokenizer, log_offset)
    validation_dataset = _build_dataset(validation_data, max_seq_len, tokenizer, log_offset)

    sampler = _make_weighted_sampler(
        [s.price_eur for s in train_data], exponent=settings.sampler_exponent,
    )
    batch_size = settings.batch_size
    return _Loaders(
        train=DataLoader(train_dataset, batch_size=batch_size, sampler=sampler),
        validation=DataLoader(validation_dataset, batch_size=batch_size, shuffle=False),
    )


def _build_model(
    config: TransformerConfig, device: torch.device
) -> CardPriceTransformerModel:
    """Instantiate the model on the chosen device."""
    model = CardPriceTransformerModel(config)
    model.to(device)
    return model


def _require_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training. No GPU detected.")
    return torch.device("cuda")


def _log_sequence_length_stats(max_seq_len: int, stats: dict) -> None:
    logger.info(
        "Token length stats: p95=%d, p99=%d, max=%d",
        stats["p95"], stats["p99"], stats["max"],
    )
    logger.info(
        "Chosen max_seq_len=%d (max rounded up to multiple of 8). "
        "No cards will be truncated.",
        max_seq_len,
    )


def _finalise_and_save(
    model: CardPriceTransformerModel,
    model_output: Path,
    loaded: _LoadedSamples,
    outcome: _TrainOutcome,
) -> TransformerTrainResult:
    """Move model to CPU, persist it, and assemble the train result."""
    model.cpu()
    _version, model_path = save_model(model, model.config, model_output)

    prices = [s.price_eur for s in loaded.samples]
    print(
        f"\nTraining complete. Best epoch: {outcome.best_epoch}/{outcome.epochs}, "
        f"validation_loss: {outcome.best_validation_loss:.3f}. "
        + (
            f"Early stopping triggered at epoch {outcome.final_epoch}."
            if outcome.stopped_early else ""
        )
    )
    print(f"Model saved to {model_path}")

    return TransformerTrainResult(
        model_path=model_path,
        best_epoch=outcome.best_epoch,
        best_validation_loss=outcome.best_validation_loss,
        stopped_early=outcome.stopped_early,
        final_epoch=outcome.final_epoch,
        card_count=len(loaded.samples),
        cards_skipped=loaded.cards_skipped,
        price_range_min_eur=min(prices),
        price_range_max_eur=max(prices),
        max_seq_len=model.config.max_seq_len,
    )


def train_transformer(
    inputs: TransformerTrainingInputs,
    model_output: Path = Path("models/transformer/"),
    settings: TransformerTrainingSettings = TransformerTrainingSettings(),
    architecture: TransformerArchitecture = TransformerArchitecture(),
) -> TransformerTrainResult:
    """Train a transformer model on converted card texts."""
    torch.manual_seed(settings.random_seed)
    tokenizer = load_tokenizer(inputs.vocab_path)

    loaded = _load_samples(inputs.output_dir, inputs.prices_path, inputs.printings_path)

    max_seq_len, stats = analyze_sequence_lengths(
        [s.text for s in loaded.samples], tokenizer,
    )
    _log_sequence_length_stats(max_seq_len, stats)

    config = architecture.config(max_seq_len, tokenizer.vocab_size)
    loaders = _build_loaders(loaded.samples, tokenizer, config, settings)

    device = _require_cuda_device()
    model = _build_model(config, device)
    outcome = _train_loop(model, loaders, device, settings)
    return _finalise_and_save(model, model_output, loaded, outcome)
