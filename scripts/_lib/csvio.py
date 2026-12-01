"""The CSV tables the probe and audit scripts write."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path


def write_csv(path: Path, rows: Iterable[dict], columns: Sequence[str] | None = None, *,
              extrasaction: str = "raise") -> None:
    """Write ``rows`` to ``path`` as UTF-8 CSV under a header, creating its directory.

    The columns are ``columns``, else the first row's keys (``rows`` must then
    hold one). A key outside the columns raises, unless ``extrasaction`` is
    ``"ignore"``; a column a row lacks is written empty.
    """
    if columns is None:
        rows = list(rows)
        columns = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """The rows of the UTF-8 CSV file at ``path``, keyed by its header."""
    with path.open(encoding="utf-8") as rows:
        return list(csv.DictReader(rows))
