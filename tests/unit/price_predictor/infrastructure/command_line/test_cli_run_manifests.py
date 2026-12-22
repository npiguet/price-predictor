"""``python -m price_predictor``'s run-manifest table."""

from __future__ import annotations

from pathlib import Path

import pytest

from price_predictor.infrastructure.command_line import RUN_MANIFESTS, build_parser, main
from run_files.run_manifest import READ_ONLY, subcommand_names
from tests.unit.run_manifests import assert_well_formed, fix_commits


@pytest.fixture(autouse=True)
def fixed_commits(monkeypatch):
    fix_commits(monkeypatch)


def test_every_subcommand_is_declared():
    assert sorted(RUN_MANIFESTS) == sorted(subcommand_names(build_parser()))


def test_vocabulary_writes_its_manifest(tmp_path: Path):
    out, cards = tmp_path / "vocab-run", tmp_path / "cardsfolder"

    cards.mkdir()
    (cards / "bolt.txt").write_text("name: Bolt\ntypes: instant\n", encoding="utf-8")
    argv = ["vocabulary", "--output-dir", str(out), "--cards-path", str(cards),
            "--printings-path", str(tmp_path / "AllPrintings.json")]

    assert main(argv) == 0

    document = assert_well_formed(out, command="python -m price_predictor " + " ".join(argv))
    assert document["outcome"] == "exit 0"
    assert document["inputs"] == [
        cards.resolve().as_posix(), (tmp_path / "AllPrintings.json").resolve().as_posix(),
    ]
    assert sorted(p.name for p in out.iterdir()) == ["run.json", "vocab.txt"]


def test_convert_records_in_the_directory_holding_both_trees():
    args = build_parser().parse_args([
        "convert", "--output-path", "output/effects/gen3/converted/cardsfolder",
        "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
    ])
    assert RUN_MANIFESTS["convert"].run_dir(args) == Path(
        "output/effects/gen3/converted",
    )


def test_predict_writes_none():
    assert RUN_MANIFESTS["predict sklearn"] is READ_ONLY


def test_check_convert_reports_into_the_converted_tree_by_default(tmp_path):
    converted, cards = tmp_path / "cardsfolder", tmp_path / "forge"
    converted.mkdir()
    cards.mkdir()
    args = build_parser().parse_args([
        "check-convert", "--output-path", str(converted), "--cards-path", str(cards),
    ])
    assert args.report is None
    spec = RUN_MANIFESTS["check-convert"]
    assert spec.run_dir(args) == converted
    assert args.func(args) == 0
    assert (converted / "check_report.txt").is_file()


def test_report_names_the_report_file_and_its_run_directory(tmp_path):
    converted, cards = tmp_path / "cardsfolder", tmp_path / "forge"
    converted.mkdir()
    cards.mkdir()
    report = tmp_path / "reports" / "2026-11-20-convert-check" / "check_report.txt"
    argv = ["check-convert", "--output-path", str(converted), "--cards-path", str(cards),
            "--report", str(report)]

    assert main(argv) == 0

    assert report.is_file()
    assert not (converted / "check_report.txt").exists()
    assert not (converted / "run.json").exists()
    assert_well_formed(report.parent, command="python -m price_predictor " + " ".join(argv))
