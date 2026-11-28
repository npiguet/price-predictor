"""The conversion record on disk: the sidecar and script digests, which
``run.json`` names a tree's conversion, the connector JAR's Forge commit and
collection version, and the Forge checkout's state and scripts."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pytest

from price_predictor.domain.converted_provenance import ConversionRefused
from price_predictor.infrastructure.converted_provenance import (
    collection_conversion,
    connector_collection_version,
    connector_forge_commit,
    forge_checkout,
    read_conversion,
    record_conversion,
    script_digest,
    sidecar_digest,
    workers_script_digest,
)
from tests.unit.conversion_fixtures import (
    COLLECTION_VERSION,
    FORGE_COMMIT,
    OTHER_COMMIT,
    conversion_member,
    stand_in_checkout,
    write_conversion,
    write_jar,
)

#: The one card script a test repository commits, where Forge keeps it.
_SHOCK = Path("forge-gui/res/cardsfolder/s/shock.txt")


@pytest.fixture(autouse=True)
def _checkout_at_the_jars_commit(monkeypatch):
    """The checkout stands at the connector's commit; ``real_checkout`` undoes it."""
    stand_in_checkout(monkeypatch)


def _sidecar(root: Path, relative: str, text: str = "{}") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestTheDigest:
    def test_the_same_tree_has_the_same_digest(self, tmp_path):
        _sidecar(tmp_path / "cardsfolder", "s/shock.provenance.json")
        _sidecar(tmp_path / "tokenscripts", "goblin.provenance.json")
        roots = {"cardsfolder": tmp_path / "cardsfolder", "tokenscripts": tmp_path / "tokenscripts"}

        assert sidecar_digest(roots) == sidecar_digest(dict(reversed(roots.items())))

    def test_a_resized_sidecar_moves_it(self, tmp_path):
        shock = _sidecar(tmp_path / "cardsfolder", "s/shock.provenance.json")
        roots = {"cardsfolder": tmp_path / "cardsfolder"}
        before = sidecar_digest(roots)

        shock.write_text('{"lines": []}', encoding="utf-8")

        assert sidecar_digest(roots) != before

    def test_only_sidecars_count(self, tmp_path):
        _sidecar(tmp_path / "cardsfolder", "s/shock.provenance.json")
        roots = {"cardsfolder": tmp_path / "cardsfolder"}
        before = sidecar_digest(roots)

        _sidecar(tmp_path / "cardsfolder", "s/shock.txt", "name: Shock")
        _sidecar(tmp_path / "cardsfolder", "run.json", "{}")

        assert sidecar_digest(roots) == before


class TestTheScriptDigest:
    def _roots(self, tmp_path: Path) -> dict[str, Path]:
        _sidecar(tmp_path / "cards", "s/shock.txt", "Name:Shock\n")
        _sidecar(tmp_path / "tokens", "goblin.txt", "Name:Goblin\n")
        return {"cardsfolder": tmp_path / "cards", "tokenscripts": tmp_path / "tokens"}

    def test_the_same_scripts_anywhere_have_the_same_digest(self, tmp_path):
        here = self._roots(tmp_path / "here")
        there = self._roots(tmp_path / "there")

        assert script_digest(here) == script_digest(dict(reversed(there.items())))

    def test_a_changed_script_moves_it_even_at_the_same_size(self, tmp_path):
        roots = self._roots(tmp_path)
        before = script_digest(roots)

        (tmp_path / "cards" / "s" / "shock.txt").write_text("Name:Shack\n", encoding="utf-8")

        assert script_digest(roots) != before

    def test_a_script_moved_to_the_other_tree_moves_it(self, tmp_path):
        roots = self._roots(tmp_path)
        before = script_digest(roots)

        (tmp_path / "tokens" / "goblin.txt").rename(tmp_path / "cards" / "goblin.txt")

        assert script_digest(roots) != before

    def test_only_scripts_count_and_a_missing_tree_holds_none(self, tmp_path):
        roots = self._roots(tmp_path)
        before = script_digest(roots)

        _sidecar(tmp_path / "cards", "mkzip.sh", "zip")
        _sidecar(tmp_path / "cards", "upcoming/.gitkeep", "")

        assert script_digest(roots) == before
        assert script_digest(roots | {"absent": tmp_path / "absent"}) == before

    def test_the_workers_scripts_are_forges_two_trees(self, tmp_path):
        _sidecar(tmp_path / "forge", str(_SHOCK), "Name:Shock\n")
        _sidecar(tmp_path / "forge", "forge-gui/res/tokenscripts/goblin.txt", "Name:Goblin\n")
        _sidecar(tmp_path / "forge", "forge-gui/res/editions/x.txt", "not a script")
        roots = {
            "cardsfolder": tmp_path / "forge" / "forge-gui/res/cardsfolder",
            "tokenscripts": tmp_path / "forge" / "forge-gui/res/tokenscripts",
        }

        assert workers_script_digest(tmp_path / "forge") == script_digest(roots)

    def test_a_card_archive_the_workers_would_read_instead_is_refused(self, tmp_path):
        archive = _sidecar(tmp_path / "forge", "forge-gui/res/cardsfolder/cardsfolder.zip", "")

        with pytest.raises(ConversionRefused) as refused:
            workers_script_digest(tmp_path / "forge")

        assert str(archive) in str(refused.value)


class TestATreesConversion:
    def test_the_latest_invocation_that_changed_the_tree_decides(self, tmp_path):
        root = write_conversion(
            tmp_path / "converted", conversion_member(OTHER_COMMIT), conversion_member(),
        )

        assert read_conversion(root / "cardsfolder").forge_commit == FORGE_COMMIT

    def test_a_conversion_that_did_not_finish_whole_is_refused(self, tmp_path):
        root = write_conversion(tmp_path / "converted", conversion_member(), None)

        with pytest.raises(ConversionRefused, match="did not finish whole"):
            read_conversion(root / "cardsfolder")

    def test_a_conversion_naming_no_commit_is_refused(self, tmp_path):
        root = write_conversion(tmp_path / "converted", conversion_member(None))

        with pytest.raises(ConversionRefused, match="names no Forge commit"):
            read_conversion(root / "cardsfolder")

    def test_a_run_json_of_another_command_in_the_tree_is_passed_over(self, tmp_path):
        """``encode-cards`` keeps its manifest in the card tree it encodes beside."""
        root = write_conversion(tmp_path / "converted")
        (root / "cardsfolder" / "run.json").write_text(
            '{"invocations": [{"command": "python -m sealed encode-cards"}]}',
            encoding="utf-8",
        )

        assert read_conversion(root / "cardsfolder").manifest == root / "run.json"

    def test_a_tree_with_no_run_json_is_refused_naming_where_it_looked(self, tmp_path):
        tree = tmp_path / "converted" / "cardsfolder"
        tree.mkdir(parents=True)

        with pytest.raises(ConversionRefused) as refused:
            read_conversion(tree)

        assert str(tree / "run.json") in str(refused.value)
        assert str(tree.parent / "run.json") in str(refused.value)


class TestTheConnectorsCommit:
    def test_the_manifest_names_it(self, tmp_path):
        assert connector_forge_commit(write_jar(tmp_path / "c.jar")) == FORGE_COMMIT

    def test_a_jar_built_before_it_is_refused_naming_the_jar(self, tmp_path):
        jar = write_jar(tmp_path / "c.jar", None)

        with pytest.raises(ConversionRefused) as refused:
            connector_forge_commit(jar)

        assert str(jar) in str(refused.value)
        assert "rebuild the connector" in str(refused.value)

    def test_an_unreadable_jar_is_refused_naming_it(self, tmp_path):
        jar = tmp_path / "c.jar"
        jar.write_text("not a zip", encoding="utf-8")

        with pytest.raises(ConversionRefused, match="rebuild the connector"):
            connector_forge_commit(jar)

    def test_a_matching_jar_lets_the_collection_start(self, tmp_path):
        root = write_conversion(tmp_path / "converted")

        conversion = collection_conversion(
            [root / "cardsfolder", root / "tokenscripts"], jar=write_jar(tmp_path / "c.jar"),
        )

        assert conversion.run == root
        assert conversion.collection_version == COLLECTION_VERSION

    def test_a_jar_at_another_commit_than_the_conversion_collects(self, tmp_path):
        """The scripts are compared by their digest; the commits take no part."""
        root = write_conversion(tmp_path / "converted", conversion_member(OTHER_COMMIT))

        conversion = collection_conversion(
            [root / "cardsfolder", root / "tokenscripts"], jar=write_jar(tmp_path / "c.jar"),
        )

        assert conversion.forge_commit == OTHER_COMMIT


class TestTheConnectorsCollectionVersion:
    def test_the_manifest_names_it(self, tmp_path):
        assert connector_collection_version(write_jar(tmp_path / "c.jar", version="7")) == 7

    @pytest.mark.parametrize("version", [None, "${effects.collection.version}"])
    def test_a_jar_naming_none_is_refused_naming_the_jar(self, tmp_path, version):
        jar = write_jar(tmp_path / "c.jar", version=version)
        root = write_conversion(tmp_path / "converted")

        with pytest.raises(ConversionRefused) as refused:
            collection_conversion([root / "cardsfolder"], jar=jar)

        message = str(refused.value)
        assert message.startswith("rebuild the connector")
        assert str(jar) in message
        assert "Collection-Version" in message

    def test_the_run_records_it_beside_the_conversion(self, tmp_path, monkeypatch):
        root = write_conversion(tmp_path / "converted")
        conversion = collection_conversion(
            [root / "cardsfolder"], jar=write_jar(tmp_path / "c.jar", version="4"))
        annotated: list[dict] = []
        monkeypatch.setattr(
            "price_predictor.infrastructure.converted_provenance.annotate_run",
            lambda _run, **fields: annotated.append(fields),
        )

        record_conversion(tmp_path / "records", conversion)

        assert annotated[0]["collection_version"] == 4
        assert annotated[0]["conversion"]["script_digest"] == conversion.script_digest


def _git(repository: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repository), *args], check=True, capture_output=True)


def _repository(path: Path) -> Path:
    """A real git repository holding one committed card script, where Forge
    keeps it (:data:`_SHOCK`), and a ``README.md``."""
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "test")
    (path / _SHOCK).parent.mkdir(parents=True)
    (path / _SHOCK).write_text("Name:Shock\n", encoding="utf-8")
    (path / "README.md").write_text("Forge\n", encoding="utf-8")
    _git(path, "add", _SHOCK.as_posix(), "README.md")
    _git(path, "commit", "-q", "-m", "shock")
    return path


def _head(repository: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def real_checkout(monkeypatch, tmp_path):
    """The real :func:`forge_checkout` and script digest over a real
    repository, and the conversion of its scripts and connector JAR built at
    its HEAD."""
    monkeypatch.undo()
    checkout = _repository(tmp_path / "forge")
    head = _head(checkout)
    member = conversion_member(head) | {"script_digest": workers_script_digest(checkout)}
    root = write_conversion(tmp_path / "converted", member)
    trees = [root / "cardsfolder", root / "tokenscripts"]
    return checkout, trees, write_jar(tmp_path / "c.jar", head), head


class TestTheCheckoutTheWorkersReadScriptsFrom:
    def test_a_checkout_at_the_jars_commit_lets_the_collection_start(self, real_checkout):
        checkout, trees, jar, _built_at = real_checkout

        conversion = collection_conversion(trees, jar=jar, forge=checkout)

        assert conversion.checkout_dirty is False
        assert conversion.recorded()["checkout_dirty"] is False

    def test_a_checkout_moved_after_the_build_is_refused_naming_both_commits(self, real_checkout):
        checkout, trees, jar, built_at = real_checkout
        (checkout / "bolt.txt").write_text("Name:Bolt\n", encoding="utf-8")
        _git(checkout, "add", "bolt.txt")
        _git(checkout, "commit", "-q", "-m", "bolt")

        with pytest.raises(ConversionRefused) as refused:
            collection_conversion(trees, jar=jar, forge=checkout)

        message = str(refused.value)
        assert _head(checkout) in message[:200]
        assert built_at in message[:200]
        assert str(checkout) in message
        assert str(jar) in message

    def test_a_script_changed_since_the_conversion_is_refused_naming_both_digests(
        self, real_checkout,
    ):
        checkout, trees, jar, _built_at = real_checkout
        converted = workers_script_digest(checkout)
        (checkout / _SHOCK).write_text("Name:Shock\nA:SP$ DealDamage\n", encoding="utf-8")

        with pytest.raises(ConversionRefused) as refused:
            collection_conversion(trees, jar=jar, forge=checkout)

        message = str(refused.value)
        assert converted in message[:100]
        assert workers_script_digest(checkout) in message[:180]

    def test_a_dirty_checkout_is_warned_about_and_recorded_not_refused(
        self, real_checkout, caplog,
    ):
        checkout, trees, jar, _built_at = real_checkout
        (checkout / "README.md").write_text("Forge, edited\n", encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            conversion = collection_conversion(trees, jar=jar, forge=checkout)

        assert conversion.checkout_dirty is True
        assert conversion.recorded()["checkout_dirty"] is True
        assert "uncommitted changes" in caplog.text
        assert str(checkout) in caplog.text

    def test_a_directory_that_is_no_checkout_is_refused_naming_it(self, real_checkout, tmp_path):
        _checkout, trees, jar, _built_at = real_checkout
        bare = tmp_path / "no-forge"
        bare.mkdir()

        with pytest.raises(ConversionRefused) as refused:
            collection_conversion(trees, jar=jar, forge=bare)

        assert str(bare) in str(refused.value)
        assert "no git checkout" in str(refused.value)


def test_the_checkout_gives_its_full_head_and_whether_it_is_dirty(tmp_path):
    _repository(tmp_path)
    script = tmp_path / _SHOCK

    head, dirty = forge_checkout(tmp_path)
    assert len(head) == 40
    assert dirty is False

    script.write_text("Name:Shock\nA:SP$ DealDamage\n", encoding="utf-8")
    assert forge_checkout(tmp_path) == (head, True)


def test_no_checkout_gives_no_commit(tmp_path):
    assert forge_checkout(tmp_path / "absent") == (None, False)
