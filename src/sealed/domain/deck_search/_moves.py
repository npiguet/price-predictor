"""Deck search's working deck and its single-card moves.

A ``WorkingDeck`` is the deck a search is changing (23 nonland cards and
some lands) and the pool cards outside it, all as pool indices. It
enumerates every legal one-step move as one score batch and applies the
move the search chose.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

NONLAND_DECK_SIZE = 23
DECK_SIZE = 40
# 17: the most nonbasic lands a search may take; basics shrink to 0 there
MAX_LANDS_IN_DECK = DECK_SIZE - NONLAND_DECK_SIZE


class MoveKind(IntEnum):
    """The four single-card local-search operators."""
    SWAP_NONLAND = 0
    SWAP_LAND = 1
    ADD_LAND = 2
    REMOVE_LAND = 3


@dataclass(frozen=True, slots=True)
class Move:
    """One candidate modification of the working deck.

    Field meaning per ``kind``:

    - ``SWAP_NONLAND``: ``position`` indexes into ``deck_nonlands``;
      ``new_card`` and ``old_card`` are pool indices.
    - ``SWAP_LAND``: ``position`` indexes into ``deck_lands``;
      ``new_card`` and ``old_card`` are pool indices.
    - ``ADD_LAND``: ``new_card`` is the pool index to append.
    - ``REMOVE_LAND``: ``position`` indexes into ``deck_lands``;
      ``old_card`` is the pool index being returned to ``lands_remaining``.
    """
    kind: MoveKind
    position: int = -1
    new_card: int = -1
    old_card: int = -1


@dataclass(frozen=True)
class CandidateBatch:
    """Every legal move of a working deck and the decks they lead to.

    ``indices`` and ``mask`` are ``(B, max_len)`` arrays of pool indices and
    real-card slots, one row per candidate deck; ``moves[i]`` is the move
    that produces row ``i``.
    """

    indices: np.ndarray
    mask: np.ndarray
    moves: list[Move]

    @property
    def size(self) -> int:
        return self.indices.shape[0]


@dataclass
class WorkingDeck:
    """The deck a search is changing and the pool cards outside it, as pool indices."""

    deck_nonlands: list[int]
    deck_lands: list[int]
    nonlands_remaining: list[int]
    lands_remaining: list[int]

    def candidate_batch(self) -> CandidateBatch:
        """Enumerate every legal one-step move and produce the score batch.

        The batch is built via vectorized numpy slice assignments on a
        pre-filled "base deck" template — never materializing per-candidate
        Python lists. With B ≈ 1100 candidates per iteration this avoids the
        ~2200 list allocations the per-candidate copy/concat pattern would
        otherwise incur.
        """
        return _CandidateRows(self).fill()

    def apply(self, move: Move) -> None:
        """Make ``move``: each changed list is replaced by a new list."""
        _APPLY[move.kind](self, move)


def _swap_nonland(deck: WorkingDeck, move: Move) -> None:
    deck.deck_nonlands = deck.deck_nonlands.copy()
    deck.deck_nonlands[move.position] = move.new_card
    deck.nonlands_remaining = [
        s for s in deck.nonlands_remaining if s != move.new_card
    ] + [move.old_card]


def _swap_land(deck: WorkingDeck, move: Move) -> None:
    deck.deck_lands = deck.deck_lands.copy()
    deck.deck_lands[move.position] = move.new_card
    deck.lands_remaining = [
        idx for idx in deck.lands_remaining if idx != move.new_card
    ] + [move.old_card]


def _add_land(deck: WorkingDeck, move: Move) -> None:
    deck.deck_lands = deck.deck_lands + [move.new_card]
    deck.lands_remaining = [idx for idx in deck.lands_remaining if idx != move.new_card]


def _remove_land(deck: WorkingDeck, move: Move) -> None:
    deck.deck_lands = deck.deck_lands.copy()
    deck.deck_lands.pop(move.position)
    deck.lands_remaining = deck.lands_remaining + [move.old_card]


_APPLY: dict[MoveKind, Callable[[WorkingDeck, Move], None]] = {
    MoveKind.SWAP_NONLAND: _swap_nonland,
    MoveKind.SWAP_LAND: _swap_land,
    MoveKind.ADD_LAND: _add_land,
    MoveKind.REMOVE_LAND: _remove_land,
}


class _CandidateRows:
    """Fills a candidate batch one block of rows per move kind, in the order
    swap nonland, swap land, add land, remove land.

    Every row starts as a copy of the base deck (nonland cards then lands);
    each block overwrites the slots its move changes.
    """

    def __init__(self, deck: WorkingDeck) -> None:
        self._deck = deck
        self._n_nonlands = len(deck.deck_nonlands)
        self._base = np.asarray(deck.deck_nonlands + deck.deck_lands, dtype=np.int64)
        self._base_len = len(self._base)
        self._can_add = len(deck.deck_lands) < MAX_LANDS_IN_DECK
        n_lands = len(deck.deck_lands)
        n_lr = len(deck.lands_remaining)
        batch_size = (
            self._n_nonlands * len(deck.nonlands_remaining)
            + n_lands * n_lr
            + (n_lr if self._can_add else 0)
            + n_lands
        )
        max_len = self._base_len + (1 if self._can_add else 0)
        self._indices = np.zeros((batch_size, max_len), dtype=np.int64)
        self._mask = np.zeros((batch_size, max_len), dtype=bool)
        self._indices[:, :self._base_len] = self._base
        self._mask[:, :self._base_len] = True
        self._moves: list[Move] = []
        self._row = 0

    def fill(self) -> CandidateBatch:
        deck = self._deck
        self._swaps(MoveKind.SWAP_NONLAND, 0, deck.deck_nonlands, deck.nonlands_remaining)
        self._swaps(MoveKind.SWAP_LAND, self._n_nonlands, deck.deck_lands, deck.lands_remaining)
        if self._can_add:
            self._additions()
        self._removals()
        return CandidateBatch(self._indices, self._mask, self._moves)

    def _next_rows(self, count: int) -> slice:
        rows = slice(self._row, self._row + count)
        self._row += count
        return rows

    def _swaps(
        self, kind: MoveKind, first_slot: int, deck_cards: list[int], replacements: list[int],
    ) -> None:
        """Position ``i`` of ``deck_cards`` cycles through ``replacements``."""
        replacements_arr = np.asarray(replacements, dtype=np.int64)
        for i, old in enumerate(deck_cards):
            self._indices[self._next_rows(len(replacements)), first_slot + i] = replacements_arr
            self._moves.extend(Move(kind, i, int(new), old) for new in replacements)

    def _additions(self) -> None:
        """Append each remaining land at slot ``base_len`` (deck length grows by 1)."""
        lands = self._deck.lands_remaining
        rows = self._next_rows(len(lands))
        self._indices[rows, self._base_len] = np.asarray(lands, dtype=np.int64)
        self._mask[rows, self._base_len] = True
        self._moves.extend(Move(MoveKind.ADD_LAND, new_card=int(new)) for new in lands)

    def _removals(self) -> None:
        """Shift the lands after the removed one left and mask the last real slot."""
        last = self._base_len - 1
        for i, old in enumerate(self._deck.deck_lands):
            row = self._next_rows(1).start
            slot = self._n_nonlands + i
            self._indices[row, slot:last] = self._base[slot + 1:self._base_len]
            self._mask[row, last] = False
            self._moves.append(Move(MoveKind.REMOVE_LAND, position=i, old_card=old))
