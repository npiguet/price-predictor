"""Match-level domain concepts: the two sides, who won, and the records of a
played match and of each of its games."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from sealed.domain.deck import Deck


class Side(Enum):
    """The two players in a match. Encoded as ``A`` / ``B`` in the data files."""

    A = "A"
    B = "B"

    @classmethod
    def parse(cls, value: str, *, label: str = "side") -> "Side":
        """Parse the single-char wire form, raising a ``label``-named error."""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"{label} must be 'A' or 'B', got {value!r}"
            ) from None


def match_winner(wins_a: int, wins_b: int) -> Side | None:
    """Return the winning ``Side``, or ``None`` for a tie.

    Names the ``wins_a > wins_b`` comparison the match readers reimplement.
    Best-of-odd matches never tie, but ``None`` is returned defensively so
    callers don't have to assume that.
    """
    if wins_a > wins_b:
        return Side.A
    if wins_b > wins_a:
        return Side.B
    return None


@dataclass
class MatchOutcome:
    """One match from ``match-outcomes.txt`` (see ``specs/2026-03-28-sealed-deck-picker.md``)."""

    timestamp: str
    run_id: str
    set_code: str
    method_a: str
    method_b: str
    deck_a: Deck
    deck_b: Deck
    games: str  # per-game winner sequence, e.g. "ABB"
    play: str   # per-game play-first sequence, same length as games
    duration_s: int

    @property
    def wins_a(self) -> int:
        return self.games.count("A")

    @property
    def wins_b(self) -> int:
        return self.games.count("B")

    @property
    def winner(self) -> Deck:
        """The match-winning deck (ties resolve to deck B, matching `>`)."""
        return self.deck_a if match_winner(self.wins_a, self.wins_b) is Side.A else self.deck_b

    @property
    def loser(self) -> Deck:
        return self.deck_b if match_winner(self.wins_a, self.wins_b) is Side.A else self.deck_a

    @property
    def winner_names(self) -> list[str]:
        return list(self.winner.cards)

    @property
    def loser_names(self) -> list[str]:
        return list(self.loser.cards)


@dataclass(frozen=True)
class CardsPlayedRow:
    """One game's per-side card-play record (Python mirror of the Java record)."""

    timestamp: str
    run_id: str
    set_code: str
    method_a: str
    method_b: str
    cards_played_a: list[str]
    cards_played_b: list[str]
    cards_not_played_a: list[str]
    cards_not_played_b: list[str]
    winner: Side
    starter: Side
