"""Record IO: round-trip, trailing-partial tolerance, resume count (FR-012, FR-013)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from draft.domain.draft_record import Booster, Drafter, DraftRecord
from draft.infrastructure import cli
from draft.infrastructure.drafts_corpus import (
    MissingDraftField,
    _format_record_line,
    _record_from_dict,
    _record_to_dict,
    append_record,
    count_complete_records,
    read_records,
)


def _record(draft_id: str) -> DraftRecord:
    return DraftRecord(
        draft_id=draft_id,
        run_id="run-1",
        timestamp="2026-06-01T00:00:00Z",
        drafters=[
            Drafter(agent="forge-full", deck=["Plains"] * 40, deck_score=12.5),
            Drafter(agent="forge-r30", deck=[], deck_score=None),
        ],
        boosters=[
            Booster(set_code="BLB", picks=["A", "B", "C"]),
            Booster(set_code="BLB", picks=["D", "E", "F"]),
        ],
    )


def test_dict_round_trip() -> None:
    rec = _record("d1")
    assert _record_from_dict(_record_to_dict(rec)) == rec


def test_write_read_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "drafts.jsonl"
    recs = [_record("d1"), _record("d2"), _record("d3")]
    with open(path, "a", encoding="utf-8") as out:
        for rec in recs:
            append_record(out, rec)
    assert list(read_records(path)) == recs


def test_line_is_newline_free() -> None:
    line = _format_record_line(_record("d1"))
    assert "\n" not in line


def test_trailing_partial_line_tolerated(tmp_path: Path) -> None:
    path = tmp_path / "drafts.jsonl"
    good = _format_record_line(_record("d1"))
    # Two complete lines, then a partial (truncated, no trailing newline).
    path.write_text(good + "\n" + good + "\n" + good[: len(good) // 2], encoding="utf-8")
    read = list(read_records(path))
    assert len(read) == 2
    assert all(r.draft_id == "d1" for r in read)


def test_count_complete_records(tmp_path: Path) -> None:
    path = tmp_path / "drafts.jsonl"
    good = _format_record_line(_record("d1"))
    path.write_text(good + "\n" + good + "\n" + "partial-no-newline", encoding="utf-8")
    assert count_complete_records(path) == 2


def test_count_and_read_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "absent.jsonl"
    assert count_complete_records(path) == 0
    assert list(read_records(path)) == []


def _without_drafters(record: DraftRecord) -> str:
    """``record``'s corpus line with its ``drafters`` field left out."""
    data = _record_to_dict(record)
    del data["drafters"]
    return json.dumps(data)


def _corpus_without_drafters(path: Path) -> Path:
    """A corpus whose second record has no ``drafters`` field."""
    lines = [_format_record_line(_record("d1")), _without_drafters(_record("d2"))]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def test_a_record_without_drafters_is_refused_naming_the_field_and_line(tmp_path: Path) -> None:
    path = _corpus_without_drafters(tmp_path / "drafts.jsonl")
    with pytest.raises(MissingDraftField, match=r"line 2, has no 'drafters' field"):
        list(read_records(path))


def test_resuming_a_corpus_without_drafters_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "drafts.jsonl"
    path.write_text(_without_drafters(_record("d1")) + "\n", encoding="utf-8")
    with pytest.raises(MissingDraftField, match="'drafters'"):
        count_complete_records(path)


def test_a_command_reading_a_corpus_without_drafters_exits_2(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    path = _corpus_without_drafters(tmp_path / "drafts.jsonl")
    monkeypatch.setattr(sys, "argv", [
        "draft", "analyze-generated-decks", "--agent", "forge-full",
        "--drafts-path", str(path), "--cards-path", str(tmp_path), "--no-rarity",
    ])
    with pytest.raises(SystemExit) as exit_:
        cli.main()
    assert exit_.value.code == 2
    assert "has no 'drafters' field" in capsys.readouterr().err
