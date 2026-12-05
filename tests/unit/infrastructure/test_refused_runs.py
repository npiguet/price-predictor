"""A run that stopped for its workers' engine is told apart in ``run.json``,
so a later run does not credit its shards."""

from __future__ import annotations

import json
from pathlib import Path

from price_predictor.infrastructure.run_manifest import MANIFEST_NAME, refused_run_ids
from price_predictor.infrastructure.worker_log_files import WorkerLogFiles
from price_predictor.infrastructure.worker_log_scan import WorkerLogReport
from tests.unit.worker_status_line import hooks_document, status_line

_GAP = "hook X is absent"


def _report_over(tmp_path: Path, *, gaps: tuple[str, ...]) -> WorkerLogReport:
    logs = WorkerLogFiles(tmp_path, "run")
    with open(logs.path_for(0), "ab") as handle:
        handle.write(status_line("a", hooks=hooks_document(gaps=gaps)).encode("utf-8"))
        handle.write(b"\n")
    report = WorkerLogReport(logs, 1)
    report.scan()
    report.review_engine(played=True)
    return report


def test_a_refused_run_records_why_in_the_manifest_fields(tmp_path):
    fields = _report_over(tmp_path, gaps=(_GAP,)).manifest_fields()

    assert _GAP in fields["engine_refusal"]


def test_a_whole_engine_adds_no_member_to_the_manifest_fields(tmp_path):
    assert "engine_refusal" not in _report_over(tmp_path, gaps=()).manifest_fields()


def _manifest(directory: Path, *invocations: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_NAME).write_text(
        json.dumps({"invocations": list(invocations)}), encoding="utf-8")


def test_the_refused_runs_of_a_directory_are_the_invocations_that_recorded_a_refusal(tmp_path):
    _manifest(
        tmp_path,
        {"command": "collect-altered-cards", "run_id": "good"},
        {"command": "collect-altered-cards", "run_id": "bad", "engine_refusal": "a gap"},
        {"command": "collect-coverage"},
    )

    assert refused_run_ids(tmp_path) == {"bad": "a gap"}


def test_a_directory_with_no_readable_manifest_has_no_refused_run(tmp_path):
    assert refused_run_ids(tmp_path) == {}
    (tmp_path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert refused_run_ids(tmp_path) == {}
