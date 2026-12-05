"""Builders shared by the shard-IO tests."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from tests.unit.effects.builders import as_older_generation, gen3_fixture_records

#: The older generations a shard-IO test writes a shard of.
_EARLIER = ("gen-1", "gen-2")


def _older_shard(path: Path, generation: str) -> Path:
    """The gen-3 fixture's records as ``generation`` wrote them."""
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for data in gen3_fixture_records():
            out.write(json.dumps(as_older_generation(data, generation)) + "\n")
    return path


def _curated(root: Path, shard: Path) -> Path:
    """A curated dataset every one of whose shards is a copy of ``shard``:
    its training shard and both validation samples, beside a manifest."""
    import shutil

    from effects.domain.corpus_manifest import CuratedShard
    from effects.infrastructure.corpus_store import CorpusStore
    from effects.infrastructure.curated_shards import count_records
    from tests.unit.effects.application.test_train_startup import _manifest

    store = CorpusStore(root / "corpus")
    store.training_dir.mkdir(parents=True)
    store.samples_dir.mkdir(parents=True)
    shutil.copyfile(shard, store.training_dir / "t.jsonl.gz")
    for stratum in ("card-disjoint", "game-disjoint"):
        shutil.copyfile(shard, store.sample_path(stratum))
    listed = CuratedShard("t.jsonl.gz", count_records(store.training_dir / "t.jsonl.gz"))
    store.save(_manifest(shards={"training": (listed,)}))
    return store.directory
