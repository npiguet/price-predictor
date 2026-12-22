"""The files of a round robin: every A deck against every B deck.

A work directory holds one matches file per worker and, beside each, the
outcomes file that worker writes. Read one after the other, the matches files
list the matches row by row: match ``k`` of ``n`` × ``n`` plays A deck
``k // n`` against B deck ``k % n``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypeVar

from sealed.domain.playtest_results import PlaytestOutcome

T = TypeVar("T")

_MATCHES_FILE_RE = re.compile(r"^playtest-matches-(\d+)\.txt$")


def write_matches(
    work_dir: Path, decks: tuple[list[list[str]], list[list[str]]], workers: int,
) -> None:
    """Share the matches of the A ``decks`` against the B ones out over
    ``workers`` matches files, in place of any round robin already there."""
    for old in find_matches_files(work_dir):
        outcomes_file_of(old).unlink(missing_ok=True)
        old.unlink()
    a_decks, b_decks = decks
    lines = ["|".join(a) + ";" + "|".join(b) for a in a_decks for b in b_decks]
    for i, chunk in enumerate(split_evenly(lines, workers)):
        (work_dir / f"playtest-matches-{i}.txt").write_text(
            "\n".join(chunk) + "\n", encoding="utf-8")


def split_evenly(seq: list[T], n: int) -> list[list[T]]:
    """Split ``seq`` into ``n`` chunks as evenly as possible, preserving order.

    The first ``len(seq) % n`` chunks receive one extra element.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    chunk_size, remainder = divmod(len(seq), n)
    chunks: list[list[T]] = []
    offset = 0
    for i in range(n):
        size = chunk_size + (1 if i < remainder else 0)
        chunks.append(seq[offset:offset + size])
        offset += size
    return chunks


def find_matches_files(work_dir: Path) -> list[Path]:
    """The directory's matches files, in the order their matches were laid out."""
    numbered = [
        (int(match.group(1)), path)
        for path in work_dir.iterdir()
        if (match := _MATCHES_FILE_RE.match(path.name))
    ]
    return [path for _, path in sorted(numbered)]


def decks_per_side(matches_files: list[Path]) -> int:
    """How many decks each side has: the square root of the matches laid out."""
    total = sum(len(_filled_lines(path)) for path in matches_files)
    n = int(round(total ** 0.5))
    if n * n != total:
        raise RuntimeError(
            f"--resume: match files total {total} rows, which is not a perfect"
            f" square (cannot infer the pool count)"
        )
    return n


def outcomes_file_of(matches_file: Path) -> Path:
    """The outcomes file a worker writes beside its matches file."""
    return Path(str(matches_file) + "-outcomes.txt")


def read_outcomes(matches_files: list[Path], n: int) -> list[list[PlaytestOutcome]]:
    """``outcome[a][b]`` of each A deck against each B deck, ``n`` to a side.

    A worker that was given no match leaves no outcomes file.
    """
    played = [
        PlaytestOutcome(*map(int, line.split(";")[:2]))
        for path in map(outcomes_file_of, matches_files) if path.exists()
        for line in _filled_lines(path)
    ]
    return [played[a * n:(a + 1) * n] for a in range(n)]


def _filled_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip()]
