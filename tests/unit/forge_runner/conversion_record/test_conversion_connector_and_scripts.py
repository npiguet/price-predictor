"""What a conversion is tied to beyond its card scripts: the connector's key
code (the classes that decide a provenance key), and the one Forge checkout
that holds the scripts it read."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pytest

from forge_runner.conversion_record._rules import (
    Conversion,
    ConversionRefused,
    require_same_conversion,
)
from forge_runner.conversion_record._trees import (
    collection_conversion,
    connector_digest,
    scripts_checkout,
)
from price_predictor.infrastructure.command_line import _corpus as cli_corpus
from tests.unit.conversion_fixtures import (
    FORGE_COMMIT,
    conversion_member,
    stand_in_checkout,
    write_conversion,
    write_jar,
)
from tests.unit.forge_runner.conversion_record.test_trees import _head, _repository

_KEY = "com/pricepredictor/connector/effects/ProvenanceKey.class"
_NESTED = "com/pricepredictor/connector/effects/TraitScript$Root.class"
_ELSEWHERE = "com/pricepredictor/connector/GamePlayer.class"
_RESOLVER = "com/pricepredictor/connector/effects/ProvenanceResolver.class"


def _jar_of(path: Path, entries: dict[str, bytes]) -> Path:
    write_jar(path)
    with zipfile.ZipFile(path, "a") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path


class TestTheConnectorsKeyCode:
    @pytest.fixture(autouse=True)
    def _checkout_at_the_jars_commit(self, monkeypatch):
        stand_in_checkout(monkeypatch)

    def test_a_rebuild_and_a_change_elsewhere_leave_the_digest(self, tmp_path):
        built = _jar_of(tmp_path / "a.jar", {_KEY: b"key", _ELSEWHERE: b"one"})
        rebuilt = _jar_of(tmp_path / "b.jar", {_ELSEWHERE: b"two", _KEY: b"key"})

        assert connector_digest(built) == connector_digest(rebuilt)

    def test_a_change_to_the_collection_time_resolver_leaves_the_digest(self, tmp_path):
        """The resolver joins records against the sidecars and writes none."""
        before = _jar_of(tmp_path / "a.jar", {_KEY: b"key", _RESOLVER: b"one"})
        after = _jar_of(tmp_path / "b.jar", {_KEY: b"key", _RESOLVER: b"two"})

        assert connector_digest(before) == connector_digest(after)

    @pytest.mark.parametrize("name", [_KEY, _NESTED])
    def test_a_changed_key_class_moves_it(self, tmp_path, name):
        before = _jar_of(tmp_path / "a.jar", {name: b"one"})
        after = _jar_of(tmp_path / "b.jar", {name: b"two"})

        assert connector_digest(before) != connector_digest(after)

    def test_a_connector_of_other_key_code_than_the_conversions_is_refused(self, tmp_path):
        recorded = connector_digest(_jar_of(tmp_path / "old.jar", {_KEY: b"one"}))
        root = write_conversion(
            tmp_path / "converted", conversion_member() | {"connector_digest": recorded})
        trees = [root / "cardsfolder", root / "tokenscripts"]
        changed = _jar_of(tmp_path / "new.jar", {_KEY: b"two"})

        with pytest.raises(ConversionRefused, match="key code"):
            collection_conversion(trees, jar=changed)

    def test_the_same_key_code_lets_the_collection_start(self, tmp_path):
        jar = _jar_of(tmp_path / "c.jar", {_KEY: b"one"})
        root = write_conversion(
            tmp_path / "converted",
            conversion_member() | {"connector_digest": connector_digest(jar)})

        conversion = collection_conversion([root / "cardsfolder", root / "tokenscripts"], jar=jar)

        assert conversion.connector_digest == connector_digest(jar)
        assert conversion.recorded()["connector_digest"] == connector_digest(jar)

    def test_a_conversion_recorded_without_a_digest_is_not_compared(self, tmp_path):
        """The conversions made before the digest was recorded keep working."""
        root = write_conversion(tmp_path / "converted")
        jar = _jar_of(tmp_path / "c.jar", {_KEY: b"anything"})

        conversion = collection_conversion([root / "cardsfolder", root / "tokenscripts"], jar=jar)

        assert conversion.connector_digest == ""


class TestARecordsDirectoryAndItsTree:
    def _conversion(self, digest: str) -> Conversion:
        return Conversion(
            Path("run.json"), FORGE_COMMIT, False, "d" * 64, connector_digest=digest)

    def test_two_connector_digests_that_differ_are_refused(self):
        with pytest.raises(ConversionRefused):
            require_same_conversion(self._conversion("a" * 64), self._conversion("b" * 64))

    @pytest.mark.parametrize(("recorded", "wanted"), [("", "b" * 64), ("a" * 64, ""), ("", "")])
    def test_a_side_without_a_digest_is_not_compared(self, recorded, wanted):
        require_same_conversion(self._conversion(recorded), self._conversion(wanted))


class TestTheCheckoutHoldingTheScripts:
    def test_the_commit_is_that_of_the_checkout_holding_the_paths(self, tmp_path):
        checkout = _repository(tmp_path / "other-forge")
        cards, tokens = checkout / "cardsfolder", checkout / "tokenscripts"
        cards.mkdir()
        tokens.mkdir()

        assert scripts_checkout(cards, tokens) == (_head(checkout), False)

    def test_two_checkouts_are_refused_naming_both(self, tmp_path):
        first = _repository(tmp_path / "first")
        second = _repository(tmp_path / "second")

        with pytest.raises(ConversionRefused) as refused:
            scripts_checkout(first, second)

        assert "first" in str(refused.value)
        assert "second" in str(refused.value)

    def test_scripts_in_no_checkout_name_no_commit(self, tmp_path):
        (tmp_path / "plain").mkdir()

        assert scripts_checkout(tmp_path / "plain") == (None, False)

    def test_convert_refuses_two_checkouts_before_touching_the_trees(self, tmp_path):
        first = _repository(tmp_path / "first")
        second = _repository(tmp_path / "second")
        launched: list[bool] = []
        args = _args(first, second, tmp_path)

        code = cli_corpus._converted(args, lambda: launched.append(True) or 0)

        assert code == cli_corpus._UNTOUCHED_EXIT
        assert launched == []


def _args(cards: Path, tokens: Path, tmp_path: Path):
    return argparse.Namespace(
        cards_path=str(cards), tokens_path=str(tokens),
        output_path=str(tmp_path / "o"), tokens_output_path=str(tmp_path / "t"),
    )

