"""The conversions a records directory records, each at its invocation's
collection version."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from price_predictor.domain.converted_provenance import ConversionRefused
from price_predictor.infrastructure.converted_provenance import read_conversion
from price_predictor.infrastructure.records_conversion import (
    recorded_collection_version,
    records_conversions,
    require_collectable,
    require_joinable,
)
from tests.unit.conversion_fixtures import (
    COLLECTION_VERSION,
    OTHER_COMMIT,
    conversion_member,
    write_conversion,
)


def _records(root: Path, *invocations: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "run.json").write_text(json.dumps({"invocations": list(invocations)}), encoding="utf-8")
    return root


def _collected(commit: str | None = None, *, version: int | None = COLLECTION_VERSION,
               **member: object) -> dict:
    """A collecting invocation's entry: its conversion and collection version."""
    conversion = conversion_member(*([commit] if commit else [])) | member
    return {"conversion": conversion} | ({} if version is None else {"collection_version": version})


def _wanted(tmp_path: Path, version: int | None = COLLECTION_VERSION):
    """The tree's conversion, as a collection checked at ``version`` holds it."""
    tree = read_conversion(write_conversion(tmp_path / "converted") / "cardsfolder")
    return replace(tree, collection_version=version)


def test_every_invocations_conversion_is_read_and_one_recording_none_is_passed_over(tmp_path):
    _records(tmp_path / "records", _collected(), {"command": "x"})
    _records(tmp_path / "records" / "sub", _collected(OTHER_COMMIT, version=2))

    found = records_conversions(tmp_path / "records")

    assert {
        path.parent.name: [(c.forge_commit[0], c.collection_version) for c in cs]
        for path, cs in found.items()
    } == {"records": [("a", 1)], "sub": [("b", 2)]}


class TestACollectionIntoIt:
    def test_one_differing_invocation_among_agreeing_ones_refuses(self, tmp_path):
        _records(tmp_path / "records", _collected(), _collected(sidecar_digest="e" * 64))

        with pytest.raises(ConversionRefused, match="holds one conversion"):
            require_collectable(tmp_path / "records", _wanted(tmp_path))

    def test_records_at_another_forge_commit_with_the_same_digests_and_version_accept_it(
        self, tmp_path,
    ):
        _records(tmp_path / "records", _collected(OTHER_COMMIT))

        require_collectable(tmp_path / "records", _wanted(tmp_path))

    @pytest.mark.parametrize("version", [2, None], ids=["another", "none"])
    def test_records_of_another_collection_version_refuse_it(self, tmp_path, version):
        _records(tmp_path / "records", _collected(version=version))

        with pytest.raises(ConversionRefused, match="^records: sidecars .* version 1"):
            require_collectable(tmp_path / "records", _wanted(tmp_path))

    def test_a_directory_recording_nothing_collects_against_any_tree(self, tmp_path):
        _records(tmp_path / "records", {"command": "collect-coverage"})

        require_collectable(tmp_path / "records", _wanted(tmp_path))


def _shard(directory: Path) -> Path:
    shard = directory / "records-x.jsonl.gz"
    shard.write_bytes(b"")
    return shard


class TestBuildingACorpusFromIt:
    def test_records_at_another_forge_commit_of_one_version_join_the_tree(self, tmp_path):
        records = _records(tmp_path / "records", _collected(OTHER_COMMIT), _collected())

        require_joinable(records, [_shard(records)], _wanted(tmp_path, None))

    def test_records_of_two_versions_are_refused(self, tmp_path):
        records = _records(tmp_path / "records", _collected())
        _records(records / "later", _collected(version=2))

        with pytest.raises(ConversionRefused, match="collection versions 1, 2"):
            require_joinable(records, [_shard(records)], _wanted(tmp_path, None))

    def test_an_invocation_naming_no_version_is_refused(self, tmp_path):
        records = _records(tmp_path / "records", _collected(), _collected(version=None))

        with pytest.raises(ConversionRefused, match="names no collection_version"):
            require_joinable(records, [_shard(records)], _wanted(tmp_path, None))

    @pytest.mark.parametrize("member", [
        {"sidecar_digest": "e" * 64}, {"connector_digest": "c" * 64},
    ], ids=["sidecars", "connector"])
    def test_records_of_other_keys_are_refused_naming_both(self, tmp_path, member):
        records = _records(tmp_path / "records", _collected(**member))
        tree = replace(_wanted(tmp_path, None), connector_digest="f" * 64)

        with pytest.raises(ConversionRefused, match="^records: sidecars .*; tree: sidecars "):
            require_joinable(records, [_shard(records)], tree)


def test_the_run_names_the_version_its_last_collection_checked(tmp_path):
    run = _records(tmp_path / "records", _collected(version=2), {"command": "x"}, _collected())

    assert recorded_collection_version(run) == COLLECTION_VERSION
    assert recorded_collection_version(tmp_path / "absent") is None
