"""Writing the card embedding of every converted card that lacks one.

Hides which cards are skipped, that one failing card stops no other, and how
often progress is reported.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sealed.domain.card_encoder import CardEncoder
from sealed.infrastructure.card_files import ConvertedCards

__all__ = ["encode_cards"]


@dataclass
class EncodeCardsResult:
    """How many cards a run encoded and skipped, and one message per card that failed."""

    processed: int
    skipped: int
    errors: list[str]


def encode_cards(
    encoder: CardEncoder,
    cards: ConvertedCards,
    *,
    clean: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> EncodeCardsResult:
    """Encode every converted card of the tree ``cards`` that has no embedding yet.

    ``clean`` empties the embeddings tree first, so every card is encoded
    again. A card that fails is collected as an error and the run goes on.
    ``progress`` is called with the cards processed and skipped so far, every
    100 cards processed.
    """
    if clean:
        cards.clear_embeddings()

    run = _EncodeRun(encoder, progress)
    for slot in cards.embedding_slots():
        run.encode(slot)
    return run.result


class _EncodeRun:
    """One pass over the cards: encodes each card missing its embedding and
    tallies processed, skipped and failed cards."""

    def __init__(
        self, encoder: CardEncoder, progress: Callable[[int, int], None] | None,
    ) -> None:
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
