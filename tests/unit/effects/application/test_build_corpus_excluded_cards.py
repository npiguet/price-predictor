"""``build-corpus`` drops every record acting through an excluded card (one no
sealed pool deals, ``card_printings``) or an altered copy of one, in both
passes and every stratum, counted as ``dropped-excluded-card``; a card on the
board alone drops nothing."""

from __future__ import annotations

from dataclasses import replace

import pytest

from effects.application.corpus_survey import SurveyWorker
from effects.domain.card_printings import ExcludedCards
from effects.domain.provenance import ProvenanceKey
from effects.domain.strata import Stratum
from effects.infrastructure.card_editions import read_excluded_cards
from effects.infrastructure.shard_io import list_shards
from tests.unit.effects.application.build_corpus_support import (
    _BOLT_KEY,
    _Card,
    _resolution,
    _write_card,
    _written,
)
from tests.unit.effects.application.test_build_corpus_survey import (
    RecordSpec,
    a_config,
    a_record,
    a_state_naming,
    converted_tree,
)
from tests.unit.effects.file_builders import FORGE_CARDS_FIXTURE, write_edition, write_ended_shard

_ORACLE = "Oracle of the Alpha"
_ORACLE_FILE = "cardsfolder/o/oracle_of_the_alpha.txt"
_ORACLE_KEY = ProvenanceKey(_ORACLE_FILE, 0, "spell", 0)
_ALTERED_FILE = "altered-card-scripts/oracle_of_the_alpha_altered_0a1b2c3d.txt"
_ALTERED_KEY = ProvenanceKey(_ALTERED_FILE, 0, "spell", 0)
_EXCLUDED = ExcludedCards(frozenset({"oracle of the alpha"}))


# ── the survey ──────────────────────────────────────────────


def _survey(tmp_path, records):
    roots = converted_tree(tmp_path, _ORACLE_KEY, _BOLT_KEY, _ALTERED_KEY, cards={
        _ORACLE_FILE: "oracle of the alpha",
        _ALTERED_FILE: "oracle of the alpha altered 0a1b2c3d",
    })
    write_ended_shard(tmp_path / "records" / "run.0-a.jsonl.gz", records)
    config = a_config(tmp_path / "records", sidecar_roots=roots)
    config = replace(config, read=replace(config.read, excluded=_EXCLUDED))
    return SurveyWorker(config).survey(list_shards(tmp_path / "records")[0])


def test_the_survey_supplies_no_record_acting_through_an_excluded_card(tmp_path):
    out = _survey(tmp_path, [
        a_record(RecordSpec(record_id="o", game_id="g1", kind="rewrite", ability=(_ORACLE_KEY,))),
        a_record(RecordSpec(record_id="a", game_id="g1", kind="rewrite",
                            ability=(_ALTERED_KEY,))),
        a_record(RecordSpec(record_id="b", game_id="g1", kind="rewrite", ability=(_BOLT_KEY,)),
                 state=a_state_naming(_ORACLE)),
    ])
    assert [keys for _cell, keys in out.supply.keyed] == [(_BOLT_KEY,)]
    assert sum(out.kept.values()) == 1
    assert not out.refusals.by_reason
    assert out.excluded_card_records == 2
    assert out.games.games == {"g1"}


def test_the_survey_sends_no_excluded_record_to_a_candidate_game(tmp_path):
    """Every game a candidate (share 1): an excluded record waits for no placement."""
    roots = converted_tree(tmp_path, _ORACLE_KEY, _BOLT_KEY, cards={
        _ORACLE_FILE: "oracle of the alpha"})
    write_ended_shard(tmp_path / "records" / "run.0-a.jsonl.gz", [
        a_record(RecordSpec(record_id="o", game_id="g1", ability=(_ORACLE_KEY,))),
        a_record(RecordSpec(record_id="b", game_id="g1", ability=(_BOLT_KEY,))),
    ])
    config = a_config(tmp_path / "records", sidecar_roots=roots, share=1.0)
    config = replace(config, read=replace(config.read, excluded=_EXCLUDED))
    out = SurveyWorker(config).survey(list_shards(tmp_path / "records")[0])
    assert [record.keys for record in out.candidates] == [(_BOLT_KEY,)]


# ── the build ───────────────────────────────────────────────


_DROPPED = ("g-clean-1.oracle", "g-clean-1.altered", "g-clean-3.oracle", "g-tainted.oracle")


@pytest.fixture
def excluded_build(a_corpus, tmp_path):
    root = a_corpus.records.parent
    _write_card(root, _Card(_ORACLE_FILE, "oracle of the alpha", "draw two cards oracle"))
    _write_card(root, _Card(_ALTERED_FILE, "oracle of the alpha altered 0a1b2c3d",
                            "draw three cards oracle"))
    editions = tmp_path / "editions"
    write_edition(editions, "Alchemy", "Online", _ORACLE)
    write_edition(editions, "Core", "Core", "Common Bolt")
    a_corpus.with_extra_records([
        # Training (g-clean-1), game-disjoint (g-clean-3) and card-disjoint
        # (g-tainted) games alike.
        _resolution("g-clean-1.oracle", "g-clean-1", ability=(_ORACLE_KEY,)),
        _resolution("g-clean-1.altered", "g-clean-1", ability=(_ALTERED_KEY,)),
        _resolution("g-clean-3.oracle", "g-clean-3", ability=(_ORACLE_KEY,)),
        _resolution("g-tainted.oracle", "g-tainted", ability=(_ORACLE_KEY,)),
        _resolution("g-clean-1.board", "g-clean-1", ability=(_BOLT_KEY,),
                    entity_names=(_ORACLE,)),
    ])
    store = a_corpus.build(tmp_path / "curated", forge_editions_path=editions,
                           altered_card_scripts=str(root / "altered-card-scripts"))
    return store, editions


def test_no_stratum_holds_a_record_acting_through_an_excluded_card(excluded_build):
    store, _editions = excluded_build
    ids = {record.record_id.split("~")[0] for record in _written(store)}
    assert not ids & set(_DROPPED)
    assert "g-clean-1.board" in ids


def test_the_manifest_counts_the_dropped_records_and_records_the_exclusion(excluded_build):
    store, editions = excluded_build
    manifest = store.load()
    assert manifest.per_stratum[str(Stratum.DROPPED_EXCLUDED_CARD)] == len(_DROPPED)
    excluded = read_excluded_cards(editions, FORGE_CARDS_FIXTURE)
    assert manifest.excluded_cards_digest == excluded.digest
    assert not manifest.quality_dropped.get("no-acting-text")
