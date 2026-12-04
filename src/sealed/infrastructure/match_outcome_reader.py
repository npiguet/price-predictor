"""Read ``match-outcomes.txt``: one best-of-N match per line (torch-free).

Format, one ``;``-separated record per line (see
``specs/2026-03-28-sealed-deck-picker.md``)::

    timestamp;run_id;set_code;method_A;method_B;deckA;deckB;games;play;duration_s
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sealed.domain.deck import Deck
from sealed.domain.match import Side, match_winner
from sealed.infrastructure.delimited import parse_pipe_list, split_record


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


def parse_match_outcome(line: str) -> MatchOutcome:
    """Parse a single 10-field line from match-outcomes.txt.

    Format: ``timestamp;run_id;set_code;method_A;method_B;deckA;deckB;games;play;duration_s``.
    """
    parts = split_record(line.strip(), 10)
    timestamp, run_id, set_code, method_a, method_b = parts[0:5]
    return MatchOutcome(
        timestamp=timestamp,
        run_id=run_id,
        set_code=set_code,
        method_a=method_a,
        method_b=method_b,
        deck_a=Deck.of(parse_pipe_list(parts[5])),
        deck_b=Deck.of(parse_pipe_list(parts[6])),
        games=parts[7],
        play=parts[8],
        duration_s=int(parts[9]),
    )


def load_match_outcomes(path: Path) -> list[MatchOutcome]:
    """Load all match outcomes from a file."""
    outcomes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                outcomes.append(parse_match_outcome(line))
    return outcomes
