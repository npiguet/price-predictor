"""``train-encoder``: train a sealed encoder + five label heads + an
MLM head on the cards' winnability labels and an auxiliary mask-prediction
objective.

The pipeline streams ``cards-played.txt`` once to aggregate per-card
counters (primary, played-first and per-color slices), computes nine raw
and nine shrunk winnability labels per card per FR-011, splits cards into training/validation with
FR-018 stratification, tokenizes the corpus once, then trains the
dual-pool encoder + label heads + MLM head jointly under FR-017's
weighted MSE + cross-entropy objective and saves only the encoder
weights to its ``--model-output`` run directory.

Per FR-013, aggregation is inline: there is no separate
``aggregate-labels`` subcommand. The human-readable label snapshot goes
to ``TrainEncoderConfig.winnability_labels_path`` (``--winnability-labels-output``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from price_predictor.infrastructure.tokenizer_store import load_vocabulary
from sealed.application.train_encoder._evaluation import (
    _eval_loss,
    _EvalMetrics,
    _format_label_corrs,
)
from sealed.application.train_encoder._mlm import _MASK_TOKEN
from sealed.application.train_encoder._training_common import (
    D_MODEL,
    FF_DIM,
    RANDOM_SEED,
    _log,
)
from sealed.application.train_encoder._training_loop import (
    _BestCheckpoint,
    _EpochTrainMetrics,
    _format_trunk_grads,
    _train_epoch,
)
from sealed.application.train_encoder._training_setup import (
    CardSplit,
    _build_training_setup,
    _TrainingSetup,
)
from sealed.application.winnability_labels import WinnabilityLabelTable, split_cards
from sealed.infrastructure.card_files import ConvertedCards
from sealed.infrastructure.checkpoints import save_sealed_encoder
from sealed.infrastructure.corpus_files import iter_cards_played

# ── Config ──────────────────────────────────────────────────────────────


@dataclass
class TrainEncoderConfig:
    cards_played_path: Path
    cards_folder: Path
    vocab_path: Path
    model_output_dir: Path
    #: The winnability-label snapshot, a table for inspection that the effects
    #: package's decodability battery also reads (``--winnability-labels``).
    winnability_labels_path: Path
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-4
    patience: int = 20
    dropout: float = 0.1
    n_layers: int = 6
    n_heads: int = 4
    n_pool_queries: int = 4
    pool_mode: str = "dual"
    shrinkage_k: float = 20.0
    mlm_weight: float = 0.1
    mlm_mask_prob: float = 0.15

    # d_model / ff_dim default to the FR-022 constants but are tunable via
    # --d-model / --ff-dim for architecture experiments; random_seed stays
    # hardcoded.
    d_model: int = D_MODEL
    ff_dim: int = FF_DIM
    random_seed: int = RANDOM_SEED


# ── Pre-flight ──────────────────────────────────────────────────────────


class PreFlightError(RuntimeError):
    """Raised when a pre-flight check fails. Carries an exit code so the
    CLI handler can map directly to ``contracts/cli.md`` § Exit codes.
    """

    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _check_vocabulary(config: TrainEncoderConfig) -> None:
    if not config.vocab_path.exists():
        raise PreFlightError(
            f"Vocabulary file not found: {config.vocab_path}. "
            "Run python -m sealed build-vocab first.",
            exit_code=2,
        )
    vocab = load_vocabulary(config.vocab_path)
    if _MASK_TOKEN not in vocab:
        raise PreFlightError(
            f"Vocabulary at {config.vocab_path} is missing the reserved "
            f"{_MASK_TOKEN!r} token required by the MLM auxiliary loss "
            "(FR-009a). Re-run python -m sealed build-vocab to refresh.",
            exit_code=2,
        )


def _check_cards_played(config: TrainEncoderConfig) -> None:
    if (
        not config.cards_played_path.exists()
        or config.cards_played_path.stat().st_size == 0
    ):
        raise PreFlightError(
            f"cards-played.txt missing or empty: {config.cards_played_path}. "
            "Run python -m sealed match-outcomes to collect data first.",
            exit_code=3,
        )


def _check_cards_folder(config: TrainEncoderConfig) -> None:
    if not config.cards_folder.is_dir() or not any(
        config.cards_folder.rglob("*.txt")
    ):
        raise PreFlightError(
            f"Cards folder is empty or missing: {config.cards_folder}. "
            "Run python -m price_predictor convert to build the corpus.",
            exit_code=4,
        )


def _check_divisibility(config: TrainEncoderConfig) -> None:
    # d_model / n_heads / n_pool_queries divisibility is validated again
    # inside SealedEncoderConfig.__post_init__, but we surface it as exit
    # code 6 at the CLI handler level (the dataclass raises ValueError).
    if config.d_model % config.n_pool_queries != 0:
        raise PreFlightError(
            f"d_model ({config.d_model}) must be divisible by n_pool_queries "
            f"({config.n_pool_queries})",
            exit_code=6,
        )
    if config.d_model % config.n_heads != 0:
        raise PreFlightError(
            f"d_model ({config.d_model}) must be divisible by n_heads "
            f"({config.n_heads})",
            exit_code=6,
        )


def _run_preflight(config: TrainEncoderConfig) -> None:
    _check_vocabulary(config)
    _check_cards_played(config)
    _check_cards_folder(config)
    _check_divisibility(config)


# ── Pipeline stages ─────────────────────────────────────────────────────

#: How many of the cards dropped for want of a converted text are named.
_MISSING_CARD_DISPLAY_CAP: int = 20


def _labels_from_corpus(
    config: TrainEncoderConfig, locator: ConvertedCards,
) -> WinnabilityLabelTable:
    """Label the cards of ``cards-played.txt``, drop those with no converted
    text and write the labels' snapshot.
    """
    _log(f"Reading {config.cards_played_path}")
    labels = WinnabilityLabelTable.from_games(
        iter_cards_played(config.cards_played_path), locator, config.shrinkage_k)
    _log(f"Aggregated counters for {len(labels)} card(s)")

    dropped = labels.drop_cards_without_text(locator)
    if dropped:
        _warn_of_dropped_cards(dropped)
        _log(f"Continuing with {len(labels)} card(s) after dropping {len(dropped)}")

    _log(
        f"Built label map: {len(labels)} card(s) with "
        f"wins_when_in_deck + losses_when_in_deck > 0",
    )

    winnability_labels_path = Path(config.winnability_labels_path)
    labels.write_snapshot(winnability_labels_path)
    _log(f"Wrote winnability-label snapshot to {winnability_labels_path}")
    return labels


def _warn_of_dropped_cards(names: list[str]) -> None:
    """Name the first of the cards the corpus holds and no converted text does:
    they cannot be tokenized, so the run goes on without them (FR-023d)."""
    head = names[:_MISSING_CARD_DISPLAY_CAP]
    suffix = f" (and {len(names) - len(head)} more)" if len(names) > len(head) else ""
    _log(
        f"WARNING: {len(names)} card(s) referenced by cards-played.txt "
        f"have no converted .txt under the cards folder; dropping them from "
        f"training. First {len(head)}: " + ", ".join(head) + suffix
        + ". Run python -m price_predictor convert to add them."
    )


def _card_split(config: TrainEncoderConfig, labels: WinnabilityLabelTable) -> CardSplit:
    """Split the labelled cards, refusing a split with an empty side."""
    training_names, validation_names = split_cards(
        {name: labels.shrunk(name) for name in labels})
    if not training_names or not validation_names:
        raise RuntimeError(
            f"Not enough cards for a training/validation split: "
            f"training={len(training_names)}, validation={len(validation_names)}"
        )
    _log(f"Card-level split: {len(training_names)} training / {len(validation_names)} validation")
    return CardSplit(training_names, validation_names)


def _epoch_line(
    progress: str, train: _EpochTrainMetrics, validation: _EvalMetrics, improved: bool,
) -> str:
    """One epoch's loss summary line; ``progress`` reads ``Epoch <e>/<n>``."""
    marker = "*" if improved else " "
    return (
        f"{progress}  "
        f"training_loss={train.total:.4f} "
        f"(reg={train.reg:.4f}, mlm={train.mlm:.4f} ppl={math.exp(train.mlm):.1f})  "
        f"validation_loss={validation.total:.4f} "
        f"(reg={validation.reg:.4f}, mlm={validation.mlm:.4f} ppl={validation.mlm_perplexity:.1f} "
        f"acc={validation.mlm_top1_accuracy * 100:.1f}%)  "
        f"best={marker}"
    )


def _train_epochs(
    config: TrainEncoderConfig, setup: _TrainingSetup,
) -> _BestCheckpoint:
    """Run the epoch loop, stopping after ``patience`` epochs without a
    better validation loss, and return the best checkpoint seen.
    """
    model, ctx = setup.model, setup.ctx
    best = _BestCheckpoint()
    epochs_since_best = 0
    for epoch in range(1, config.epochs + 1):
        train = _train_epoch(model, setup.training_loader, setup.stepper, ctx)
        validation = _eval_loss(model, setup.validation_loader, ctx)
        improved = best.update(model, epoch, validation.total)
        _log(_epoch_line(f"Epoch {epoch}/{config.epochs}", train, validation, improved))
        _log("  " + _format_label_corrs(validation.label_correlations))
        _log("  " + _format_trunk_grads(train, ctx.mlm_weight))
        epochs_since_best = 0 if improved else epochs_since_best + 1
        if not improved and epochs_since_best >= config.patience:
            _log(
                f"Early stop after {epochs_since_best} epochs "
                f"without improvement.",
            )
            break
    return best


def _save_best(
    config: TrainEncoderConfig, setup: _TrainingSetup, best: _BestCheckpoint,
) -> Path:
    """Restore the best epoch's weights, save the encoder, return its file."""
    model = setup.model
    if best.best_state_dict is not None:
        model.load_state_dict(best.best_state_dict)
        _log(
            f"Restored best epoch {best.best_epoch} "
            f"(validation_loss={best.best_validation_loss:.4f})",
        )

    saved = save_sealed_encoder(model, config.model_output_dir)
    _log(
        f"Best epoch: {best.best_epoch}, validation_loss: {best.best_validation_loss:.4f}. "
        f"Saved {saved}",
    )
    return saved


def train_encoder(config: TrainEncoderConfig) -> Path:
    """Execute the train-encoder pipeline.

    Returns the saved encoder's file, which ``latest.pt`` beside it copies.
    Raises ``PreFlightError`` on pre-flight failure (CLI handler maps to exit codes). Cards
    referenced by ``cards-played.txt`` that lack a converted ``.txt`` are
    reported via a log warning and dropped — they do not block the run.
    """
    _run_preflight(config)
    locator = ConvertedCards(config.cards_folder)
    labels = _labels_from_corpus(config, locator)
    split = _card_split(config, labels)
    setup = _build_training_setup(config, labels, split, locator)
    best = _train_epochs(config, setup)
    return _save_best(config, setup, best)
