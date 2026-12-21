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


@dataclass
class EncodeCardsResult:
    processed: int
    skipped: int
    errors: list[str]


class EncodeCardsUseCase:
    """Scan a directory of converted card .txt files and produce card embeddings.

    ``cards`` is the converted-card tree (a ``ConvertedCardLocator`` over
    ``config``'s two paths): it names each card's embedding slot and writes
    the embeddings. Already-encoded cards (whose slot holds a file) are
    skipped, and ``clean`` empties the embeddings tree first. Errors in
    individual cards are collected; processing continues.
    """

    def execute(
        self,
        config: EncodeCardsConfig,
        encoder,
        cards,
        progress: Callable[[int, int], None] | None = None,
    ) -> EncodeCardsResult:
        if config.clean:
            cards.clear_embeddings()

        run = _EncodeRun(encoder, cards, progress)
        for txt_path, npz_path in cards.embedding_slots():
            run.encode(txt_path, npz_path)
        return run.result


class _EncodeRun:
    """One pass over the cards: encodes each card missing its ``.npz`` and
    tallies processed, skipped and failed cards."""

    def __init__(
        self, encoder, cards, progress: Callable[[int, int], None] | None,
    ) -> None:
        self._encoder = encoder
        self._cards = cards
        self._progress = progress
        self.result = EncodeCardsResult(processed=0, skipped=0, errors=[])

    def encode(self, txt_path: Path, npz_path: Path) -> None:
        if npz_path.exists():
            self.result.skipped += 1
            return
        try:
            converted = ConvertedCardText.from_file(txt_path)
            embedding = self._encoder.encode(converted)
            self._cards.save_embedding(npz_path, embedding)
        except Exception as exc:
            self.result.errors.append(f"{txt_path}: {exc}")
            return
        self.result.processed += 1
        if self._progress and self.result.processed % 100 == 0:
            self._progress(self.result.processed, self.result.skipped)
