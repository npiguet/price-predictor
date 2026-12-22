"""``python -m price_predictor``'s run-manifest table."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from price_predictor.infrastructure.command_line import _corpus as cli_corpus
from price_predictor.infrastructure.command_line import _main as cli
from run_files.run_manifest import READ_ONLY, subcommand_names
from tests.unit.run_manifests import assert_well_formed, fix_commits


@pytest.fixture(autouse=True)
def fixed_commits(monkeypatch):
    fix_commits(monkeypatch)


def test_every_subcommand_is_declared():
    assert sorted(cli.RUN_MANIFESTS) == sorted(subcommand_names(cli.build_parser()))


def test_vocabulary_writes_its_manifest(tmp_path: Path, monkeypatch):
    from price_predictor import __main__ as entry

    out, cards = tmp_path / "vocab-run", tmp_path / "cardsfolder"

    def build_vocabulary(args):
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.output_dir) / "vocab.txt").write_text("[PAD]\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(cli_corpus, "run_vocabulary", build_vocabulary)
    argv = ["vocabulary", "--output-dir", str(out), "--cards-path", str(cards),
            "--printings-path", str(tmp_path / "AllPrintings.json")]
    monkeypatch.setattr(sys, "argv", ["price_predictor", *argv])

    assert entry.main() == 0

    document = assert_well_formed(out, command="python -m price_predictor " + " ".join(argv))
    assert document["outcome"] == "exit 0"
    assert document["inputs"] == [
        cards.resolve().as_posix(), (tmp_path / "AllPrintings.json").resolve().as_posix(),
    ]
    assert sorted(p.name for p in out.iterdir()) == ["run.json", "vocab.txt"]


def test_convert_records_in_the_directory_holding_both_trees():
    args = cli.build_parser().parse_args([
        "convert", "--output-path", "output/effects/gen3/converted/cardsfolder",
        "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
    ])
    assert cli.RUN_MANIFESTS["convert"].run_dir(args) == Path(
        "output/effects/gen3/converted",
    )


def test_predict_writes_none():
    assert cli.RUN_MANIFESTS["predict sklearn"] is READ_ONLY


def test_check_convert_reports_into_the_converted_tree_by_default(tmp_path):
    converted, cards = tmp_path / "cardsfolder", tmp_path / "forge"
    converted.mkdir()
    cards.mkdir()
    args = cli.build_parser().parse_args([
        "check-convert", "--output-path", str(converted), "--cards-path", str(cards),
    ])
    assert args.report is None
    spec = cli.RUN_MANIFESTS["check-convert"]
    assert spec.run_dir(args) == converted
    assert cli.run_check_convert(args) == 0
    assert (converted / "check_report.txt").is_file()


def test_report_names_the_report_file_and_its_run_directory(tmp_path, monkeypatch):
    from price_predictor import __main__ as entry

    converted, cards = tmp_path / "cardsfolder", tmp_path / "forge"
    converted.mkdir()
    cards.mkdir()
    report = tmp_path / "reports" / "2026-11-20-convert-check" / "check_report.txt"
    argv = ["check-convert", "--output-path", str(converted), "--cards-path", str(cards),
            "--report", str(report)]
    monkeypatch.setattr(sys, "argv", ["price_predictor", *argv])

    assert entry.main() == 0

    assert report.is_file()
    assert not (converted / "check_report.txt").exists()
    assert not (converted / "run.json").exists()
    assert_well_formed(report.parent, command="python -m price_predictor " + " ".join(argv))
