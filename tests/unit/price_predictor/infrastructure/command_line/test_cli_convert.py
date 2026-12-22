"""``python -m price_predictor convert``: the flags it hands ``ConvertMain``."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from forge_runner import jvm
from price_predictor.infrastructure.command_line import build_parser

PATHS = [
    "--cards-path", "forge/cardsfolder",
    "--tokens-path", "forge/tokenscripts",
    "--output-path", "output/effects/gen3/converted/cardsfolder",
    "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
]


@pytest.fixture
def launched(monkeypatch) -> dict:
    """The JVM command ``convert`` builds, recorded instead of run."""
    seen: dict = {}

    def build(**kwargs):
        seen.update(kwargs)
        return ["java", kwargs["main_class"], *kwargs["main_args"]]

    monkeypatch.setattr(jvm, "build_jvm_command", build)
    def record(convert, run_dir, sources, outputs):
        seen["record"] = {"run_dir": run_dir, "sources": sources, "outputs": outputs}
        return convert()

    monkeypatch.setattr("forge_runner.conversion_record.convert_and_record", record)
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, check: subprocess.CompletedProcess(cmd, 3),
    )
    return seen


def _convert(argv: list[str]) -> int:
    args = build_parser().parse_args(["convert", *argv])
    return args.func(args)


def test_convert_passes_every_path_and_returns_the_mains_exit(launched):
    assert _convert(PATHS) == 3

    assert launched["main_class"] == "com.pricepredictor.connector.ConvertMain"
    assert launched["main_args"] == [
        "--cards-path", "forge/cardsfolder",
        "--output-path", "output/effects/gen3/converted/cardsfolder",
        "--tokens-path", "forge/tokenscripts",
        "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
    ]


def test_convert_records_what_it_read_and_wrote_in_the_directory_holding_both_trees(launched):
    _convert(PATHS)

    converted = Path("output/effects/gen3/converted")
    assert launched["record"] == {
        "run_dir": converted,
        "sources": (Path("forge/cardsfolder"), Path("forge/tokenscripts")),
        "outputs": (converted / "cardsfolder", converted / "tokenscripts"),
    }


def test_a_missing_connector_jar_exits_2_before_anything_is_read(launched, monkeypatch, caplog):
    def no_jar(**_kwargs):
        raise FileNotFoundError("Connector JAR not found")

    monkeypatch.setattr(jvm, "build_jvm_command", no_jar)

    assert _convert(PATHS) == 2
    assert "record" not in launched
    assert "Connector JAR not found" in caplog.text


def test_convert_passes_replace_through(launched):
    _convert([*PATHS, "--replace"])

    assert launched["main_args"][-1] == "--replace"
    assert launched["main_args"].count("--replace") == 1


@pytest.mark.parametrize("flag", ["--output-path", "--tokens-output-path"])
def test_convert_has_no_default_output_tree(flag, launched):
    index = PATHS.index(flag)
    without = PATHS[:index] + PATHS[index + 2:]

    with pytest.raises(SystemExit):
        _convert(without)
    assert launched == {}
