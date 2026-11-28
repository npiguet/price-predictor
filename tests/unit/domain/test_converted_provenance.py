"""The conversion record's rules: reading the latest conversion from a
``run.json`` document, the JAR manifest's commit and collection version, the
refusal of other card scripts than the ones converted, and what a records
directory holds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from price_predictor.domain.converted_provenance import (
    Conversion,
    ConversionRefused,
    latest_conversion,
    manifest_collection_version,
    manifest_forge_commit,
    recorded_conversions,
    require_one_version,
    require_same_conversion,
    require_same_scripts,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "f" * 40
MANIFEST = Path("converted/run.json")
SCRIPTS = "5" * 64
SIDECARS = "d" * 64


def test_a_document_with_no_conversion_names_none():
    assert latest_conversion({"invocations": [{"command": "convert"}]}, MANIFEST) is None
    assert latest_conversion({}, MANIFEST) is None


def test_the_latest_recorded_conversion_is_read():
    document = {"invocations": [
        {"conversion": {"forge_commit": "f" * 40, "script_digest": "s"}},
        {"conversion": {"forge_commit": COMMIT, "forge_dirty": True, "sidecar_digest": "d",
                        "script_digest": SCRIPTS}},
        {"command": "a refused convert, which changed nothing"},
    ]}

    assert latest_conversion(document, MANIFEST) == Conversion(
        MANIFEST, COMMIT, True, "d", script_digest=SCRIPTS)


def test_a_short_commit_is_no_commit():
    document = {"invocations": [{"conversion": {"forge_commit": COMMIT[:11]}}]}

    with pytest.raises(ConversionRefused, match="names no Forge commit"):
        latest_conversion(document, MANIFEST)


def test_a_conversion_recorded_without_a_script_digest_is_refused():
    document = {"invocations": [{"conversion": {"forge_commit": COMMIT, "sidecar_digest": "d"}}]}

    with pytest.raises(ConversionRefused, match="no script digest.*reconvert the tree"):
        latest_conversion(document, MANIFEST)


def test_the_manifest_names_the_commit_even_folded():
    text = f"Manifest-Version: 1.0\r\nForge-Commit: {COMMIT[:20]}\r\n {COMMIT[20:]}\r\n"

    assert manifest_forge_commit(text) == COMMIT


@pytest.mark.parametrize("text", [
    "Manifest-Version: 1.0\r\n",
    "Forge-Commit: \r\n",
    "Forge-Commit: ${forge.commit}\r\n",
])
def test_a_manifest_without_a_full_commit_names_none(text):
    assert manifest_forge_commit(text) is None


def test_the_manifest_names_the_collection_version():
    text = f"Manifest-Version: 1.0\r\nForge-Commit: {COMMIT}\r\nCollection-Version: 12\r\n"

    assert manifest_collection_version(text) == 12


@pytest.mark.parametrize("value", ["", "0", "-1", "1.0", "${effects.collection.version}", "v1"])
def test_a_manifest_without_a_positive_version_names_none(value):
    assert manifest_collection_version(f"Collection-Version: {value}\r\n") is None
    assert manifest_collection_version("Manifest-Version: 1.0\r\n") is None


class TestTheScripts:
    def test_other_scripts_are_refused_naming_both_digests_first(self):
        conversion = Conversion(MANIFEST, COMMIT, False, SIDECARS, script_digest=SCRIPTS)

        with pytest.raises(ConversionRefused) as refused:
            require_same_scripts(conversion, "6" * 64, Path("forge"))

        message = str(refused.value)
        assert message.index(SCRIPTS) < 40
        assert message.index("6" * 64) < 130

    def test_the_same_scripts_pass_at_any_commit(self):
        conversion = Conversion(MANIFEST, OTHER_COMMIT, False, SIDECARS, script_digest=SCRIPTS)

        require_same_scripts(conversion, SCRIPTS, Path("forge"))


def _collected(
    commit: str = COMMIT, *, sidecars: str = SIDECARS, connector: str = "c" * 64,
    version: int | None = 1,
) -> Conversion:
    return Conversion(
        Path("records/run.json"), commit, False, sidecars, connector_digest=connector,
        script_digest=SCRIPTS, collection_version=version,
    )


class TestARecordsDirectory:
    def test_another_forge_commit_with_the_same_digests_and_version_is_the_same(self):
        require_same_conversion(_collected(OTHER_COMMIT), _collected())

    def test_a_tree_of_the_records_conversion_at_another_forge_commit_joins(self):
        """``build-corpus`` compares the trees' own conversion, which names no version."""
        require_same_conversion(_collected(OTHER_COMMIT), _collected(version=None))

    @pytest.mark.parametrize("recorded", [
        _collected(sidecars="e" * 64), _collected(connector="b" * 64),
        _collected(version=2), _collected(version=None),
    ], ids=["sidecars", "connector", "version", "no version"])
    def test_another_conversion_or_version_refuses_a_collection_naming_both_first(
        self, recorded,
    ):
        with pytest.raises(ConversionRefused) as refused:
            require_same_conversion(recorded, _collected())

        message = str(refused.value)
        assert message.startswith("records: sidecars ")
        assert message.index("; collection: sidecars ") < 130
        assert message.index("holds one conversion at one collection version") < 280

    def test_another_sidecar_digest_refuses_a_tree_whatever_the_version(self):
        with pytest.raises(ConversionRefused, match="; tree: sidecars "):
            require_same_conversion(_collected(sidecars="e" * 64), _collected(version=None))

    def test_one_version_passes(self):
        require_one_version([_collected(), _collected(OTHER_COMMIT)])
        require_one_version([])

    def test_two_versions_are_refused_naming_both(self):
        with pytest.raises(ConversionRefused, match="collection versions 1, 2: "):
            require_one_version([
                _collected(), replace(_collected(version=2), manifest=Path("b/run.json"))])

    def test_an_invocation_naming_no_version_is_refused_as_collected_before_it(self):
        with pytest.raises(ConversionRefused, match="names no collection_version"):
            require_one_version([_collected(), _collected(version=None)])

    def test_each_invocations_version_is_read_beside_its_conversion(self):
        member = {"forge_commit": COMMIT, "sidecar_digest": SIDECARS, "script_digest": SCRIPTS}
        document = {"invocations": [
            {"conversion": member, "collection_version": 3},
            {"conversion": member},
            {"conversion": member, "collection_version": True},
            {"command": "x", "collection_version": 4},
        ]}

        recorded = recorded_conversions(document, MANIFEST)

        assert [c.collection_version for c in recorded] == [3, None, None]
