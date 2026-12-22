"""``python -m price_predictor convert``: the flags it hands ``ConvertMain``."""

from __future__ import annotations

import subprocess

import pytest

from forge_runner import jvm
from price_predictor.infrastructure.command_line import _corpus as cli_corpus
from price_predictor.infrastructure.command_line import _main as cli

PATHS = [
    "--cards-path", "forge/cardsfolder",
    "--tokens-path", "forge/tokenscripts",
    "--output-path", "output/effects/gen3/converted/cardsfolder",
    "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
]


@pytest.fixture
def launched(monkeypatch) -> dict:
    """The JVM command ``run_convert`` builds, recorded instead of run."""
    seen: dict = {}

    def build(**kwargs):
        seen.update(kwargs)
        return ["java", kwargs["main_class"], *kwargs["main_args"]]

    monkeypatch.setattr(jvm, "build_forge_classpath", lambda **_kw: "forge.jar")
    monkeypatch.setattr(jvm, "build_jvm_command", build)
    # Read before the JVM runs (test_cli_convert_conversion.py), through git.
    monkeypatch.setattr(
        "forge_runner.conversion_record.scripts_checkout", lambda *_paths: (None, False),
    )
    monkeypatch.setattr(cli_corpus, "_connector_digest", lambda: "")
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, check: subprocess.CompletedProcess(cmd, 3),
    )
    return seen


def _convert(argv: list[str]) -> int:
    return cli.run_convert(cli.build_parser().parse_args(["convert", *argv]))


def test_convert_passes_every_path_and_returns_the_mains_exit(launched):
    assert _convert(PATHS) == 3

    assert launched["main_class"] == "com.pricepredictor.connector.ConvertMain"
    assert launched["main_args"] == [
        "--cards-path", "forge/cardsfolder",
        "--output-path", "output/effects/gen3/converted/cardsfolder",
        "--tokens-path", "forge/tokenscripts",
        "--tokens-output-path", "output/effects/gen3/converted/tokenscripts",
    ]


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
