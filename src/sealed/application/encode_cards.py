"""EncodeCardsUseCase: encode converted cards to card embeddings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from price_predictor.domain.card_text import ConvertedCardText


@dataclass
class EncodeCardsConfig:
    cards_path: Path
    clean: bool = False
    #: Where the ``.npz`` files go, laid out like ``cards_path``; None puts
    #: each beside its card.
    card_embeddings_path: Path | None = None

    @property
    def card_embeddings_dir(self) -> Path:
        return self.cards_path if self.card_embeddings_path is None else self.card_embeddings_path


@dataclass
class EncodeCardsResult:
    processed: int
    skipped: int
    errors: list[str]


class EncodeCardsUseCase:
    """Scan a directory of converted card .txt files and produce card embeddings.

    Each card's ``.npz`` sits at the card's place in the embeddings tree
    (beside the card unless ``card_embeddings_path`` names another tree).
    Already-encoded cards (where a matching .npz exists) are skipped, and
    ``clean`` deletes every ``.npz`` of the embeddings tree first.
    Errors in individual cards are collected; processing continues.
    """

    def execute(
        self,
        config: EncodeCardsConfig,
        encoder,
        store,
        progress: Callable[[int, int], None] | None = None,
    ) -> EncodeCardsResult:
        root = config.card_embeddings_dir
        if config.clean:
            for f in root.rglob("*.npz"):
                f.unlink()

        run = _EncodeRun(encoder, store, progress)
        for txt_path in sorted(config.cards_path.rglob("*.txt")):
            npz_path = (root / txt_path.relative_to(config.cards_path)).with_suffix(".npz")
            run.encode(txt_path, npz_path)
        return run.result


class _EncodeRun:
    """One pass over the cards: encodes each card missing its ``.npz`` and
    tallies processed, skipped and failed cards."""

    def __init__(
        self, encoder, store, progress: Callable[[int, int], None] | None,
    ) -> None:
        self._encoder = encoder
        self._store = store
        self._progress = progress
        self.result = EncodeCardsResult(processed=0, skipped=0, errors=[])

    def encode(self, txt_path: Path, npz_path: Path) -> None:
        if npz_path.exists():
            self.result.skipped += 1
            return
        try:
            converted = ConvertedCardText.from_file(txt_path)
            embedding = self._encoder.encode(converted)
            self._store.save(npz_path, embedding)
        except Exception as exc:
            self.result.errors.append(f"{txt_path}: {exc}")
            return
        self.result.processed += 1
        if self._progress and self.result.processed % 100 == 0:
            self._progress(self.result.processed, self.result.skipped)
