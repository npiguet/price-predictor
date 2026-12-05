"""The effects collectors are tied to the conversion their keys join against.

Each collector reads the conversion's record from the ``--cards-folder``
trees, refuses to start (exit 1, the reason in ``run.json``'s outcome) when
the card scripts its workers read are not the ones converted, when the
connector JAR names no commit or no collection version, or a tree names no
conversion, and keeps the conversion and the JAR's collection version in its
own ``run.json``. The conversion's Forge commit takes no part.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from effects.infrastructure import cli
from price_predictor.infrastructure import forge_classpath, run_manifest
from tests.unit.conversion_fixtures import (
    DIGEST,
    FORGE_COMMIT,
    OTHER_COMMIT,
    SCRIPT_DIGEST,
    conversion_member,
    stand_in_checkout,
    write_conversion,
    write_jar,
)

_COLLECTORS = [
    ("collect-coverage", "effects.application.collect_coverage.run"),
    ("collect-altered-cards", "effects.application.collect_altered_cards.run"),
]


@pytest.fixture(autouse=True)
def _no_real_checkouts(monkeypatch):
    monkeypatch.setattr(
        run_manifest, "read_commits",
        lambda *_args, **_kw: {"repo": "abc1234", "forge": "d44cf28", "dirty": False},
    )
    monkeypatch.setattr(forge_classpath, "check_worker_prerequisites", lambda **_kw: None)


@dataclass
class Collector:
    """One collector run through ``main`` into an existing records directory,
    over a converted tree, with a stand-in connector JAR."""

    command: str
    module: str
    monkeypatch: pytest.MonkeyPatch
    tmp_path: Path

    def jar(
        self, commit: str | None = FORGE_COMMIT, version: str | None = "1",
        scripts: str = SCRIPT_DIGEST,
    ) -> Path:
        """The connector JAR at ``commit`` and collection ``version``, beside
        a checkout at ``commit`` holding scripts of digest ``scripts``."""
        jar = write_jar(self.tmp_path / "forge-connector.jar", commit, version)
        self.monkeypatch.setattr(forge_classpath, "resolve_connector_jar", lambda: jar)
        stand_in_checkout(self.monkeypatch, commit or FORGE_COMMIT, scripts=scripts)
        return jar

    def converted(self, *members: dict | None, omit: bool = False) -> Path:
        return write_conversion(self.tmp_path / "converted", *members, omit=omit)

    def run(self, converted: Path) -> tuple[int, dict, bool]:
        """Its exit code, its entry in ``run.json`` and whether the collection
        itself was reached."""
        records = self.tmp_path / "records"
        records.mkdir(exist_ok=True)
        holdout = self.tmp_path / "holdout.txt"
        holdout.write_text("", encoding="utf-8")
        argv = [
            self.command, "--effect-records", str(records), "--exclude-cards", str(holdout),
            "--cards-folder", str(converted / "cardsfolder"),
            "--cards-folder", str(converted / "tokenscripts"),
            *(["--altered-card-scripts", str(self.tmp_path / "altered-cards")]
              if self.command == "collect-altered-cards" else []),
        ]
        self.monkeypatch.setattr(sys, "argv", ["effects", *argv])
        with patch(self.module, return_value=0) as collect, pytest.raises(SystemExit) as exit_:
            cli.main()
        document = json.loads((records / "run.json").read_text(encoding="utf-8"))
        return exit_.value.code, document["invocations"][-1], collect.called


@pytest.fixture(params=_COLLECTORS, ids=[command for command, _ in _COLLECTORS])
def collector(request, monkeypatch, tmp_path) -> Collector:
    command, module = request.param
    return Collector(command, module, monkeypatch, tmp_path)


def test_a_tree_converted_at_another_commit_of_the_same_scripts_collects(collector):
    converted = collector.converted(conversion_member(OTHER_COMMIT))
    collector.jar(FORGE_COMMIT)

    code, _entry, collected = collector.run(converted)

    assert (code, collected) == (0, True)


def test_other_scripts_than_the_converted_ones_are_refused_with_both_digests(
    collector, caplog,
):
    converted = collector.converted()
    collector.jar(scripts="6" * 64)

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (1, False)
    assert SCRIPT_DIGEST in entry["outcome"]
    assert "6" * 64 in entry["outcome"]
    assert SCRIPT_DIGEST in caplog.text


def test_the_run_keeps_the_conversion_and_the_collection_version(collector):
    converted = collector.converted()
    collector.jar(version="3")

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (0, True)
    assert entry["conversion"] == {
        "run": converted.as_posix(), "forge_commit": FORGE_COMMIT,
        "forge_dirty": False, "sidecar_digest": DIGEST, "checkout_dirty": False,
        "connector_digest": "", "script_digest": SCRIPT_DIGEST,
    }
    assert entry["collection_version"] == 3


def test_a_connector_naming_no_collection_version_is_refused_naming_the_jar(collector):
    converted = collector.converted()
    jar = collector.jar(version=None)

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (1, False)
    assert entry["outcome"].startswith(f"exit 1: {collector.command}: rebuild the connector")
    assert str(jar) in entry["outcome"]


def test_a_connector_naming_no_commit_is_refused_naming_the_jar(collector):
    converted = collector.converted()
    jar = collector.jar(None)

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (1, False)
    assert str(jar) in entry["outcome"]
    assert "rebuild the connector" in entry["outcome"]


def test_a_tree_from_before_the_record_is_refused_naming_its_path(collector):
    converted = collector.converted(omit=True)
    collector.jar()

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (1, False)
    assert str(converted / "cardsfolder") in entry["outcome"]


def test_a_dirty_conversion_is_recorded_and_warned_about_not_refused(collector, caplog):
    converted = collector.converted(conversion_member(dirty=True))
    collector.jar()

    code, entry, collected = collector.run(converted)

    assert (code, collected) == (0, True)
    assert entry["conversion"]["forge_dirty"] is True
    assert "uncommitted changes" in caplog.text


# ── a records directory holds one conversion at one version ───


def _reconverted(
    collector, commit: str = FORGE_COMMIT, digest: str = DIGEST, version: str = "1",
) -> Path:
    """The tree reconverted into the same place at ``commit`` and ``digest``,
    with a connector built at the same commit and collection ``version``."""
    collector.jar(commit, version)
    member = conversion_member(commit) | {"sidecar_digest": digest}
    return collector.converted(member)


def test_a_directory_recording_another_version_refuses_a_collection_with_both(collector):
    assert collector.run(_reconverted(collector))[0] == 0

    code, entry, collected = collector.run(_reconverted(collector, version="2"))

    assert (code, collected) == (1, False)
    assert " version 1; collection: sidecars " in entry["outcome"]
    assert " version 2: " in entry["outcome"]


def test_a_directory_recording_the_same_conversion_at_another_commit_accepts_a_run(
    collector,
):
    assert collector.run(_reconverted(collector, FORGE_COMMIT))[0] == 0

    code, _entry, collected = collector.run(_reconverted(collector, OTHER_COMMIT))

    assert (code, collected) == (0, True)


def test_a_directory_recording_another_digest_at_the_same_commit_is_refused(collector):
    assert collector.run(_reconverted(collector))[0] == 0

    code, entry, collected = collector.run(_reconverted(collector, digest="e" * 64))

    assert (code, collected) == (1, False)
    assert DIGEST in entry["outcome"]
    assert "e" * 64 in entry["outcome"]


def test_a_directory_recording_the_same_conversion_accepts_another_run(collector):
    assert collector.run(_reconverted(collector))[0] == 0

    code, _entry, collected = collector.run(_reconverted(collector))

    assert (code, collected) == (0, True)
