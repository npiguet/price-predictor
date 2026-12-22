"""``convert`` records the conversion it leaves in its ``run.json``: the Forge checkout's full
commit, whether it was dirty, its scripts' and its sidecars' digests once it finished whole;
``null`` once it may have changed the trees without finishing, or its scripts changed while it
ran; nothing when ``ConvertMain`` refused before touching them (exit 2). The JVM is stood in by a
function writing the sidecars a conversion would."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from forge_runner.conversion_record import _writer, convert_and_record
from forge_runner.conversion_record._trees import script_digest, sidecar_digest
from tests.unit.forge_runner.conversion_record.test_trees import _repository
from tests.unit.run_manifests import fix_commits, run_as_command

COMMIT = "c" * 40
CONNECTOR = "k" * 64


class _Conversion:
    """Two script trees, one script each, and the converted trees a run writes."""

    def __init__(self, root: Path) -> None:
        self.run_dir = root / "converted"
        self.sources = (root / "forge" / "cardsfolder", root / "forge" / "tokenscripts")
        self.outputs = (self.run_dir / "cardsfolder", self.run_dir / "tokenscripts")
        for folder in self.sources:
            folder.mkdir(parents=True)
            (folder / "script.txt").write_text(f"Name:{folder.name}\n", encoding="utf-8")

    def digest(self) -> str:
        return script_digest(dict(zip(("cardsfolder", "tokenscripts"), self.sources, strict=True)))

    def run(self, code: int = 0, *, then: Callable[[], None] = lambda: None) -> int:
        """Convert inside the run's manifest: write a sidecar per tree, do
        ``then``, exit with ``code``."""
        def convert() -> int:
            for folder in self.outputs:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "card.provenance.json").write_text("{}", encoding="utf-8")
            then()
            return code

        return run_as_command(self.run_dir, lambda: convert_and_record(
            convert, self.run_dir, self.sources, self.outputs), "convert")

    def invocations(self) -> list[dict]:
        document = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        return document["invocations"]


@pytest.fixture
def conversion(tmp_path, monkeypatch) -> _Conversion:
    """The scripts' checkout and the connector JAR stood in by fixed answers."""
    monkeypatch.setattr(_writer, "scripts_checkout", lambda *_paths: (COMMIT, True))
    monkeypatch.setattr(_writer, "_connector_digest", lambda: CONNECTOR)
    fix_commits(monkeypatch, forge="ccccccc", dirty=True)
    return _Conversion(tmp_path)


def test_a_whole_conversion_records_its_commit_and_digests(conversion):
    assert conversion.run() == 0

    assert conversion.invocations()[-1]["conversion"] == {
        "forge_commit": COMMIT, "forge_dirty": True,
        "script_digest": conversion.digest(),
        "sidecar_digest": sidecar_digest(
            dict(zip(("cardsfolder", "tokenscripts"), conversion.outputs, strict=True))),
        "connector_digest": CONNECTOR,
    }


def test_scripts_that_changed_while_it_ran_record_none_and_exit_1(conversion, caplog):
    before = conversion.digest()
    script = conversion.sources[1] / "script.txt"

    code = conversion.run(then=lambda: script.write_text("Name:Edited\n", encoding="utf-8"))

    assert code == 1
    assert conversion.invocations()[-1]["conversion"] is None
    assert f"scripts: before {before}, after {conversion.digest()}" in caplog.text


def test_a_failed_conversion_records_none(conversion):
    assert conversion.run(3) == 3
    assert conversion.invocations()[-1]["conversion"] is None


def test_a_refusal_before_the_trees_records_nothing(conversion):
    conversion.run()

    assert conversion.run(2) == 2

    first, second = conversion.invocations()
    assert "conversion" not in second
    assert first["conversion"]["forge_commit"] == COMMIT


def test_an_interrupted_conversion_records_none_and_goes_on_up(conversion):
    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        conversion.run(then=interrupt)

    assert conversion.invocations()[-1]["conversion"] is None


def test_scripts_in_two_checkouts_are_refused_before_anything_runs(tmp_path, caplog):
    launched: list[bool] = []

    code = convert_and_record(
        lambda: launched.append(True) or 0, tmp_path,
        sources=(_repository(tmp_path / "first"), _repository(tmp_path / "second")),
        outputs=(tmp_path / "o", tmp_path / "t"),
    )

    assert (code, launched) == (2, [])
    assert "two Forge checkouts" in caplog.text
