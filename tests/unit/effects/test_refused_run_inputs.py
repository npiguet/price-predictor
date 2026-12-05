"""``--continues`` and ``--count-from`` refuse the shards of a run that
stopped for its workers' engine: its records may carry another engine's
attribution, and nothing in a shard says so."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from effects.application.collect_coverage import CollectCoverageConfig
from effects.domain.altered_card_rounds import AlteredCardRound
from effects.infrastructure.cli_collectors import continues_error
from price_predictor.infrastructure.run_manifest import MANIFEST_NAME


def _records(directory, *run_ids, refused=()):
    directory.mkdir(parents=True, exist_ok=True)
    for run_id in run_ids:
        (directory / f"{run_id}.0-abc.jsonl.gz").write_bytes(b"")
    invocations = [
        {"command": "collect-altered-cards", "run_id": run_id,
         **({"engine_refusal": "a hook gap"} if run_id in refused else {})}
        for run_id in run_ids
    ]
    (directory / MANIFEST_NAME).write_text(
        json.dumps({"invocations": invocations}), encoding="utf-8")
    return directory


def test_continues_refuses_a_run_that_stopped_for_its_engine(tmp_path):
    records = _records(tmp_path / "records", "good", "bad", refused=("bad",))
    config = SimpleNamespace(
        round=AlteredCardRound.UNTARGETED, continues=("bad",), effect_records=records)

    error = continues_error(config)

    assert error is not None and "--continues bad" in error and "a hook gap" in error
    config.continues = ("good",)
    assert continues_error(config) is None


def test_count_from_refuses_a_directory_holding_a_run_that_stopped_for_its_engine(tmp_path):
    refused = _records(tmp_path / "refused", "bad", refused=("bad",))
    whole = _records(tmp_path / "whole", "good")

    with pytest.raises(ValueError, match="stopped for its workers' engine"):
        CollectCoverageConfig(effect_records=tmp_path / "records", count_from=(refused,))
    CollectCoverageConfig(effect_records=tmp_path / "records", count_from=(whole,))
