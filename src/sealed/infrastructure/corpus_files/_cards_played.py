"""Stream parser for ``cards-played.txt``.

Tolerates a trailing partial line (a JVM crash mid-write may leave the
final line non-newline-terminated). Mid-file malformed lines raise.

Schema (eleven semicolon-separated fields, no trailing ``;``):
``timestamp;run_id;set_code;method_A;method_B;cards_played_A;cards_played_B;
cards_not_played_A;cards_not_played_B;winner;starter``
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from price_predictor.infrastructure.append_only import iter_complete_lines
from sealed.domain.match import CardsPlayedRow, Side
from sealed.infrastructure.corpus_files._grammar import parse_pipe_list, split_record

_EXPECTED_FIELDS: int = 11


def _parse_line(line: str) -> CardsPlayedRow:
    fields = split_record(line, _EXPECTED_FIELDS)
    timestamp, run_id, set_code, method_a, method_b = fields[0:5]
    return CardsPlayedRow(
        timestamp=timestamp,
        run_id=run_id,
        set_code=set_code,
        method_a=method_a,
        method_b=method_b,
        cards_played_a=parse_pipe_list(fields[5]),
        cards_played_b=parse_pipe_list(fields[6]),
        cards_not_played_a=parse_pipe_list(fields[7]),
        cards_not_played_b=parse_pipe_list(fields[8]),
        winner=Side.parse(fields[9], label="winner"),
        starter=Side.parse(fields[10], label="starter"),
    )


def iter_cards_played(path: Path) -> Iterator[CardsPlayedRow]:
    """Stream rows from ``path``.

    Tolerates a trailing partial (non-newline-terminated) line silently —
    that's the JVM-crash-mid-write recovery path (Edge Cases), applied by the
    shared ``append_only`` primitive. Raises ``ValueError`` on a mid-file
    malformed line.
    """
    for line in iter_complete_lines(Path(path)):
        yield _parse_line(line)
