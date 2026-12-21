"""Read ``match-outcomes.txt``: one best-of-N match per line (torch-free).

Format, one ``;``-separated record per line (see
``specs/2026-03-28-sealed-deck-picker.md``)::

    timestamp;run_id;set_code;method_A;method_B;deckA;deckB;games;play;duration_s

A file whose name ends in ``.gz`` is read gzipped.
"""

from __future__ import annotations

import gzip
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO

from sealed.domain.deck import Deck
from sealed.domain.match import MatchOutcome
from sealed.infrastructure.corpus_files._grammar import parse_pipe_list, split_record


def _parse_match_outcome(line: str) -> MatchOutcome:
    parts = split_record(line, 10)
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


def _open(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def iter_match_outcomes(
    path: Path, *, on_malformed: Callable[[str], None] | None = None,
) -> Iterator[MatchOutcome]:
    """Every match of a match-outcomes file (plain or ``.gz``), in file order,
    blank lines skipped.

    A malformed line raises ``ValueError`` unless ``on_malformed`` is given: it
    is then handed the line and the line is skipped.
    """
    with _open(Path(path)) as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            try:
                yield _parse_match_outcome(line)
            except ValueError:
                if on_malformed is None:
                    raise
                on_malformed(line)
