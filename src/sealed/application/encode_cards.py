"""EncodeCardsUseCase: encode converted cards to card embeddings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class EncodeCardsConfig:
    #: Empty the embeddings tree before encoding, so every card is encoded again.
    clean: bool = False


@dataclass
class EncodeCardsResult:
    processed: int
    skipped: int
    errors: list[str]


class EncodeCardsUseCase:
    """Scan a directory of converted card .txt files and produce card embeddings.

    ``cards`` is the converted-card tree (a ``ConvertedCards``): it lists
    every card with the slot of its embedding, and a slot reads the card's
    text and takes its embedding. Already-encoded cards are skipped, and
    ``clean`` empties the embeddings tree first. Errors in individual cards
    are collected; processing continues.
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

        run = _EncodeRun(encoder, progress)
        for slot in cards.embedding_slots():
            run.encode(slot)
        return run.result


class _EncodeRun:
    """One pass over the cards: encodes each card missing its embedding and
    tallies processed, skipped and failed cards."""

    def __init__(self, encoder, progress: Callable[[int, int], None] | None) -> None:
        self._encoder = encoder
        self._progress = progress
        self.result = EncodeCardsResult(processed=0, skipped=0, errors=[])

    def encode(self, slot) -> None:
        if slot.encoded:
            self.result.skipped += 1
            return
        try:
            slot.save(self._encoder.encode(slot.text()))
        except Exception as exc:
            self.result.errors.append(f"{slot.label}: {exc}")
            return
        self.result.processed += 1
        if self._progress and self.result.processed % 100 == 0:
            self._progress(self.result.processed, self.result.skipped)
