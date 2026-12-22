"""Tests for ``winnability-labels.txt``'s columns and reader."""

from __future__ import annotations

import pytest

from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry
from sealed.application.winnability_labels._label_file import (
    LABEL_FILE_COLUMNS,
    load_labels,
    require_label_file,
)
from tests.unit.sealed.application.winnability_labels.winnability_label_rows import (
    HEADER,
    label_row,
    write_label_file,
)


def test_counters_parse_as_int_and_labels_as_float(tmp_path):
    path = write_label_file(tmp_path, [label_row("Serra Angel")])
    labels = load_labels(path)
    record = labels["Serra Angel"]
    assert record["wins_when_played"] == 60
    assert isinstance(record["wins_when_played"], int)
    assert record["shrunk_play_score"] == pytest.approx(0.4)


def test_an_empty_cell_is_none_not_zero(tmp_path):
    row = label_row("Vanilla").split(";")
    row[5] = row[6] = ""  # raw/shrunk play_score carry no signal
    path = write_label_file(tmp_path, [";".join(row)])
    record = load_labels(path)["Vanilla"]
    assert record["raw_play_score"] is None
    assert record["shrunk_play_score"] is None


def test_a_short_row_is_skipped(tmp_path):
    path = write_label_file(tmp_path, [label_row("Good"), "Truncated;1;2"])
    assert set(load_labels(path)) == {"Good"}


def test_accented_names_survive_the_utf8_read(tmp_path):
    path = write_label_file(tmp_path, [label_row("Márton Stromgald")])
    assert "Márton Stromgald" in load_labels(path)


def test_the_header_is_every_label_file_column():
    assert HEADER.split(";") == list(LABEL_FILE_COLUMNS)


def test_a_file_under_other_column_names_is_refused_by_the_missing_names(tmp_path):
    old_header = HEADER.replace("play_score", "old_play")
    path = tmp_path / "winnability-labels.txt"
    path.write_text(f"{old_header}\n{label_row('Serra Angel')}\n", encoding="utf-8")

    with pytest.raises(MissingCheckpointEntry, match="'raw_play_score', 'shrunk_play_score'"):
        load_labels(path)
    with pytest.raises(MissingCheckpointEntry, match="'raw_play_score'"):
        require_label_file(path)
