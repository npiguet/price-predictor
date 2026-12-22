"""``winnability-labels.txt``: its columns and its reader.

``sealed train-encoder`` writes the file; the ``effects`` checks and the probe
scripts read it. The writer takes its header from here.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

#: The nine winnability labels, in the order of the sealed encoder's outputs and
#: of the file's columns.
LABEL_NAMES: tuple[str, ...] = (
    "play_score", "draw_score", "played_rate", "cast_lift",
    "color_lift_W", "color_lift_U", "color_lift_B", "color_lift_R",
    "color_lift_G",
)
COUNTER_COLUMNS: tuple[str, ...] = (
    "wins_when_played", "wins_when_in_deck",
    "losses_when_played", "losses_when_in_deck",
)
#: Every column of ``winnability-labels.txt``, in its order.
LABEL_FILE_COLUMNS: tuple[str, ...] = (
    "card_name", *COUNTER_COLUMNS,
    *(f"{kind}_{label_name}" for label_name in LABEL_NAMES for kind in ("raw", "shrunk")),
)


def load_labels(path: Path) -> dict[str, dict]:
    """``winnability-labels.txt`` → ``name -> {column: value}``.

    The four counters come back as ``int``; the eighteen raw/shrunk label cells
    as ``float`` or ``None`` (an empty cell means "no signal", not "neutral
    signal" — see the file-format contract in CLAUDE.md). The file is UTF-8;
    reading it as cp1252 crashes on accented card names.

    The path is a required argument: the table lives wherever the operator's
    training data does, which for this project is a NAS mount that a test run
    must not depend on. A file without every column of
    :data:`LABEL_FILE_COLUMNS` is refused (:func:`require_label_columns`).
    """
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split(";")
        require_label_columns(header, path)
        for line in handle:
            parts = line.rstrip("\n").split(";")
            if len(parts) == len(header):
                rows[parts[0]] = _parse_record(header, parts)
    return rows


def require_label_file(path: Path) -> None:
    """Refuse the ``winnability-labels.txt`` at ``path`` unless its header holds
    every column of :data:`LABEL_FILE_COLUMNS`; reads the header only."""
    with open(path, encoding="utf-8") as handle:
        require_label_columns(handle.readline().rstrip("\n").split(";"), path)


def require_label_columns(header: Sequence[str], path: Path) -> None:
    """Raise ``MissingCheckpointEntry`` naming every column of
    :data:`LABEL_FILE_COLUMNS` that the header of the ``winnability-labels.txt``
    at ``path`` lacks, so a file written under other column names is refused
    rather than read in part."""
    missing = [column for column in LABEL_FILE_COLUMNS if column not in header]
    if missing:
        from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry

        raise MissingCheckpointEntry(
            f"Winnability-label file {path} has no column "
            f"{', '.join(repr(column) for column in missing)}. "
            "Write it again with `sealed train-encoder`."
        )


def _parse_cell(key: str, value: str) -> int | float | None:
    if key in COUNTER_COLUMNS:
        return int(value)
    return float(value) if value != "" else None


def _parse_record(header: list[str], parts: list[str]) -> dict:
    return {
        key: _parse_cell(key, value)
        for key, value in zip(header[1:], parts[1:])
    }
