"""JSONL corpus IO for a ``drafts.jsonl`` (FR-012, FR-013).

One self-contained JSON record per line, append-only. Readers tolerate a
trailing partial final line (supervisor crash mid-write); ``--resume`` counts
complete records toward ``--n-drafts``. The partial-line rule is the shared
``price_predictor.infrastructure.append_only`` primitive, which the sealed
readers use too.

Serialization lives here (infrastructure); the in-memory shape is the pure
``DraftRecord`` domain dataclass from ``draft_geometry``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import IO, Any

from draft.domain.draft_geometry import Booster, Drafter, DraftRecord
from price_predictor.infrastructure.append_only import (
    count_complete_lines,
    iter_complete_lines,
)

_JSON_SEPARATORS = (",", ":")  # compact, newline-free
_RECORD_FIELDS = ("draft_id", "run_id", "timestamp", "drafters", "boosters")


class MissingDraftField(ValueError):
    """A drafts corpus record lacks a field its reader requires."""


@contextmanager
def exit_2_on_missing_draft_field() -> Iterator[None]:
    """Turn a :class:`MissingDraftField` raised inside the block into an
    ``Error: <message>`` line on stderr and exit status 2."""
    try:
        yield
    except MissingDraftField as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def record_to_dict(record: DraftRecord) -> dict[str, Any]:
    """Convert a ``DraftRecord`` to its JSON-serializable dict form."""
    return {
        "draft_id": record.draft_id,
        "run_id": record.run_id,
        "timestamp": record.timestamp,
        "drafters": [
            {"agent": d.agent, "deck": list(d.deck), "deck_score": d.deck_score}
            for d in record.drafters
        ],
        "boosters": [
            {"set_code": b.set_code, "picks": list(b.picks)}
            for b in record.boosters
        ],
    }


def record_from_dict(data: dict[str, Any], source: str = "A drafts record") -> DraftRecord:
    """Parse a JSON dict (one corpus line) into a ``DraftRecord``.

    Raises :class:`MissingDraftField` naming ``source`` and each top-level field
    the record lacks.
    """
    missing = [name for name in _RECORD_FIELDS if name not in data]
    if missing:
        raise MissingDraftField(
            f"{source} has no {', '.join(repr(name) for name in missing)} "
            f"field{'s' if len(missing) > 1 else ''}; "
            "regenerate the corpus with `python -m draft generate-draft-data`."
        )
    drafters = [
        Drafter(
            agent=d["agent"],
            deck=list(d.get("deck", [])),
            deck_score=d.get("deck_score"),
        )
        for d in data["drafters"]
    ]
    boosters = [
        Booster(set_code=b["set_code"], picks=list(b["picks"]))
        for b in data["boosters"]
    ]
    return DraftRecord(
        draft_id=data["draft_id"],
        run_id=data["run_id"],
        timestamp=data["timestamp"],
        drafters=drafters,
        boosters=boosters,
    )


def format_record_line(record: DraftRecord) -> str:
    """Render one corpus line (compact JSON, no trailing newline)."""
    return json.dumps(record_to_dict(record), separators=_JSON_SEPARATORS)


def append_record(out: IO[str], record: DraftRecord) -> None:
    """Append one record line to an open text handle and flush.

    The caller owns the handle (opened in append mode, line-buffered) so a
    long supervisor run keeps it open across many drafts.
    """
    out.write(format_record_line(record))
    out.write("\n")
    out.flush()


def read_records(path: Path) -> Iterator[DraftRecord]:
    """Yield every complete record in ``path``; skip a trailing partial line.

    Each non-blank, newline-terminated line is parsed. A final line without a
    terminating newline (JVM/supervisor crash mid-write) is dropped. Blank
    lines are ignored. A record missing a field raises :class:`MissingDraftField`
    naming the file, the line and the field.
    """
    for number, line in enumerate(iter_complete_lines(path), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        yield record_from_dict(
            json.loads(stripped), source=f"Drafts corpus {path}, line {number},",
        )


def count_complete_records(path: Path) -> int:
    """Count complete (newline-terminated, non-blank) records for ``--resume``.

    A complete record is a non-blank line that ends in ``\\n``. A trailing
    partial final line is not counted (and left in place; the supervisor
    appends after it on its own line only if the partial is newline-free —
    matching ``count_complete_lines_and_truncate_partial`` semantics minus the
    truncation, since JSON readers already skip the partial). The first record
    is parsed, so a corpus whose records lack a field raises
    :class:`MissingDraftField` before anything is appended to it.
    """
    for _ in islice(read_records(path), 1):
        pass
    return count_complete_lines(path, skip_blank=True)
