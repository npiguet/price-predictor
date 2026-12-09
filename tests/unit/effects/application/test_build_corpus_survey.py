"""The survey pass: what the whole corpus holds, keyed by acting keys.

The survey never folds a key to its rendered ability text — that fold happens
once, in the main process (see ``test_build_corpus_decide.py``). So these tests
build records with explicit ``ability`` key tuples and check what the survey
counts against those keys.

Two populations are counted apart: rarity, the games and the held-out texts'
games over every kept record, and the training supply over the records of
games that train whatever placement decides; a candidate game keeps its
records for placement (research R3).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest

from effects.application.corpus_survey import (
    ReadConfig,
    ShardSurvey,
    SurveyConfig,
    SurveyWorker,
    merge_surveys,
    run_survey,
)
from effects.application.parallel_map import progress_line
from effects.domain.corpus_curation import game_disjoint_draw
from effects.domain.corpus_manifest import SourceShard
from effects.domain.corpus_plan import Cell, TrainingSupply
from effects.domain.event_schema import Event, EventType
from effects.domain.provenance import ProvenanceKey, ProvenanceSidecar, SidecarLine
from effects.domain.records import (
    CombatPayload,
    EffectRecord,
    Moment,
    RecordKind,
    ResolutionPayload,
    RewritePayload,
    TriggerPayload,
)
from effects.domain.split import HeldOutCards
from effects.domain.stratum_placement import PlacementRule
from effects.infrastructure.shard_io import list_shards, write_shard
from effects.infrastructure.sidecar_io import sidecar_path_for
from tests.unit.effects.builders import GEN3_FIXTURE_GAMES, GEN3_FIXTURE_RECORDS
from tests.unit.effects.file_builders import write_ended_shard, write_sidecar
from tests.unit.effects.record_builders import (
    held_out_cards,
    make_entity,
    make_record,
    make_snapshot,
)

_PAYLOAD_BY_KIND: dict[RecordKind, tuple[Moment | None, object]] = {
    RecordKind.RESOLUTION: (Moment.RESOLUTION, ResolutionPayload()),
    RecordKind.REWRITE: (
        None, RewritePayload(incoming=Event(type=EventType.ZONE_CHANGE)),
    ),
    RecordKind.COMBAT: (None, CombatPayload()),
    RecordKind.TRIGGER: (
        None, TriggerPayload(event=Event(type=EventType.ZONE_CHANGE), fired=True),
    ),
}

_BOLT = (ProvenanceKey("cardsfolder/c/common_bolt.txt", 0, "spell", 0),)
_SECRET = (ProvenanceKey("cardsfolder/s/secret.txt", 0, "spell", 0),)
_GOBLIN = (ProvenanceKey("tokenscripts/goblin_secret.txt", 0, "spell", 1),)


@dataclass(frozen=True)
class RecordSpec:
    """What names a record in ``a_record``: its ids, kind and acting ability."""

    game_id: str = "g1"
    record_id: str | None = None
    kind: str = "resolution"
    ability: tuple[ProvenanceKey, ...] | None = None


def a_record(spec: RecordSpec = RecordSpec(), **overrides) -> EffectRecord:
    """A real ``EffectRecord``: ``spec.kind`` picks the discriminator and payload."""
    record_kind = RecordKind(spec.kind)
    moment, payload = _PAYLOAD_BY_KIND[record_kind]
    extra = {"moment": moment, "payload": payload, "state": make_snapshot(), **overrides}
    if spec.record_id is not None:
        extra["record_id"] = spec.record_id
    return make_record(record_kind, game_id=spec.game_id, ability=(spec.ability or None), **extra)


def a_state_naming(*entity_names: str):
    """A snapshot whose entities carry ``entity_names``."""
    return make_snapshot(entities=tuple(make_entity(f"E-{name}", name) for name in entity_names))


def converted_tree(tmp_path, *keys: ProvenanceKey, text=None, cards=None) -> dict[str, Path]:
    """A converted tree whose sidecars render one line for each of ``keys``.

    ``sidecar_roots`` for a survey config. The survey refuses a resolution
    record whose every acting key maps to no rendered line (FR-148), so a test
    about what the survey *keys* on has to say that its keys carry text —
    otherwise it measures the refusal instead of the keying. ``text`` names
    each line's script text by its key; the default is the script's stem.
    ``cards`` names a sidecar's card by its script file; the default is the
    script's stem.
    """
    root = tmp_path / "converted"
    by_script: dict[str, list[ProvenanceKey]] = {}
    for key in keys:
        by_script.setdefault(key.script_file, []).append(key)
    for script_file, script_keys in by_script.items():
        tree, relative = script_file.split("/", 1)
        path = root / tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_sidecar(
            ProvenanceSidecar(
                card=(cards or {}).get(script_file, path.stem),
                script_file=script_file,
                lines=tuple(
                    SidecarLine(
                        line_index=index, line_kind="spell", provenance=(key,),
                        script_text=(text or {}).get(key, f"{path.stem} line {index}"),
                        prose_offset=0,
                    )
                    for index, key in enumerate(script_keys)
                ),
            ),
            sidecar_path_for(path),
        )
    return {
        tree: root / tree
        for tree in {key.script_file.split("/", 1)[0] for key in keys}
    }


#: The text ``_SECRET`` and ``_GOBLIN`` both print, and the holdout that names it.
_SECRET_TEXT = "SP$ DealDamage | NumDmg$ 9"
_HOLDOUT = held_out_cards(
    {"secret card"}, {_SECRET[0].script_file, _GOBLIN[0].script_file},
    texts={_SECRET_TEXT},
)


def a_config(
    records_dir, *, held_out: HeldOutCards | None = None, sidecar_roots=None,
    share: float = 0.0,
) -> SurveyConfig:
    return SurveyConfig(
        read=ReadConfig(
            records_dir=Path(records_dir), sidecar_roots=dict(sidecar_roots or {}),
            max_events=64,
            held_out=held_out or held_out_cards(),
            seed=42,
        ),
        heap_cap=200,
        placement=PlacementRule(
            game_disjoint_share=share, keyword_share=share, card_disjoint_text_cap=0, seed=42,
        ),
    )


def _survey_one(tmp_path, records, **config):
    write_ended_shard(tmp_path / "records" / "run.0-a.jsonl.gz", records)
    worker = SurveyWorker(a_config(tmp_path / "records", **config))
    return worker.survey(list_shards(tmp_path / "records")[0])


def test_survey_counts_records_classes_and_games(tmp_path):
    write_ended_shard(tmp_path / "run.0-a.jsonl.gz", [
        a_record(RecordSpec(record_id="run.0-a.0", game_id="g1", kind="rewrite")),
        a_record(RecordSpec(record_id="run.0-a.1", game_id="g1", kind="rewrite")),
        a_record(RecordSpec(record_id="run.0-a.2", game_id="g2", kind="combat", ability=())),
    ])

    survey = run_survey(tmp_path, config=a_config(tmp_path), workers=1)

    # The three records and the two games' markers.
    assert survey.totals.records == 5
    assert survey.totals.games.games == {"g1", "g2"}
    assert survey.totals.games.held_out == set()


def test_survey_marks_every_game_naming_a_held_out_card(tmp_path):
    # Both records are refused: no sidecar root, so the acting key reads as an
    # unconverted script and FR-148's no-acting-text rule takes it. g1 is
    # still marked held out -- a game naming a held-out card is marked before
    # any of its records is judged, so no quality rule can unmark its game.
    keys = (ProvenanceKey("cardsfolder/b/bear.txt", 0, "spell", 0),)
    write_ended_shard(tmp_path / "run.0-a.jsonl.gz", [
        a_record(
            RecordSpec(record_id="run.0-a.0", game_id="g1", ability=keys),
            state=a_state_naming("Soul Echo"),
        ),
        a_record(
            RecordSpec(record_id="run.0-a.1", game_id="g2", ability=keys),
            state=a_state_naming("Grizzly Bears"),
        ),
    ])

    survey = run_survey(
        tmp_path,
        config=a_config(tmp_path, held_out=held_out_cards({"soul echo"})),
        workers=1,
    )

    assert survey.totals.games.held_out == {"g1"}


def test_survey_counts_games_not_records_for_rarity(tmp_path):
    # One ability, three records, two games: rarity must read 2.
    keys = (ProvenanceKey("cardsfolder/b/bear.txt", 0, "spell", 0),)
    write_ended_shard(tmp_path / "run.0-a.jsonl.gz", [
        a_record(RecordSpec(record_id="run.0-a.0", game_id="g1", ability=keys)),
        a_record(RecordSpec(record_id="run.0-a.1", game_id="g1", ability=keys)),
        a_record(RecordSpec(record_id="run.0-a.2", game_id="g2", ability=keys)),
    ])

    survey = run_survey(
        tmp_path, config=a_config(tmp_path, sidecar_roots=converted_tree(tmp_path, *keys)),
        workers=1,
    )

    assert len(survey.totals.rarity.key_games[keys]) == 2
    assert survey.totals.rarity.key_records[keys] == 3


def test_survey_records_each_shards_name_relative_to_the_corpus_root(tmp_path):
    (tmp_path / "depleted").mkdir()
    write_ended_shard(tmp_path / "depleted" / "run.0-a.jsonl.gz", [a_record()])

    survey = run_survey(tmp_path, config=a_config(tmp_path), workers=1)

    assert [s.name for s in survey.shards] == ["depleted/run.0-a.jsonl.gz"]


def _part(name: str, games: set[str], hashes: tuple[int, ...], *, heap_cap: int = 2):
    supply = TrainingSupply(heap_cap)
    for value in hashes:
        supply.add(_CELL, _BOLT, value)
    part = ShardSurvey(
        shard=SourceShard(name=name, size=0), supply=supply, records=len(hashes),
    )
    part.games.games = set(games)
    for game in games:
        part.rarity.note(_BOLT, game)
    return part


#: The one cell the merge tests put their records in.
_CELL = Cell("rewrite", family="Moved")


def test_merging_shard_surveys_unions_games_and_sums_records():
    merged = merge_surveys(
        [_part("a", {"g1"}, (10,)), _part("b", {"g2"}, (20,))], heap_cap=2,
    )
    assert merged.totals.rarity.key_records[_BOLT] == 2
    assert len(merged.totals.rarity.key_games[_BOLT]) == 2
    assert sorted(merged.totals.supply.heaps[_CELL, _BOLT].values()) == [10, 20]
    assert merged.totals.supply.keyed[_CELL, _BOLT] == 2
    assert merged.split_games == 0


def test_a_game_found_in_two_shards_is_counted(tmp_path):
    """A raw shard is one JVM lifetime; a game in two means the routing guessed."""
    merged = merge_surveys(
        [_part("a", {"g1"}, (10,)), _part("b", {"g1", "g2"}, (20,))], heap_cap=2,
    )
    assert merged.split_games == 1


def test_merging_supplies_kept_at_different_heap_sizes_fails_loudly():
    """No silent truncation: a heap merged into a smaller one loses hashes."""
    with pytest.raises(ValueError, match="cannot merge"):
        merge_surveys([_part("a", {"g1"}, (10,), heap_cap=5)], heap_cap=2)


def test_a_defective_record_is_counted_and_otherwise_ignored(tmp_path):
    """A record with no acting ability is not a key, a class or a game (FR-148)."""
    from effects.domain.record_quality import QualityDefect

    out = _survey_one(tmp_path, [
        a_record(RecordSpec(record_id="clean", game_id="g1", ability=_BOLT)),
        a_record(RecordSpec(record_id="junk", game_id="g2", ability=())),
    ], sidecar_roots=converted_tree(tmp_path, *_BOLT))

    assert out.refusals.by_reason == {QualityDefect.NO_ABILITY: 1}
    assert out.records == 4  # and each game's marker
    assert out.games.games == {"g1"}


class TestProgressSaysWhetherToWait:
    """A count alone does not answer the question an operator is asking."""

    def test_the_line_carries_the_rate_and_what_is_left(self):
        line = progress_line(done=100, total=3205, elapsed=120.0)
        assert "100 of 3205" in line
        assert "50/min" in line          # 100 shards in 2 minutes
        assert "62 min left" in line     # 3105 remaining at 50/min

    def test_a_pass_that_has_just_started_reports_no_rate_rather_than_dividing_by_zero(self):
        assert "0 of 10" in progress_line(done=0, total=10, elapsed=0.0)

    def test_the_last_line_says_nothing_is_left(self):
        assert "0 min left" in progress_line(done=10, total=10, elapsed=5.0)


def test_a_refused_record_still_routes_its_game_to_the_card_disjoint_stratum(tmp_path):
    """Held-out routing is decided before the quality check.

    A game whose only mention of a held-out card sits on a record the quality
    rules refuse is still a game that played that card.
    """
    out = _survey_one(tmp_path, [
        a_record(
            RecordSpec(record_id="junk", game_id="g1", ability=()),
            state=a_state_naming("Soul Echo"),
        ),
    ], held_out=held_out_cards({"soul echo"}))

    assert out.games.held_out == {"g1"}
    assert out.games.games == set()


# ── the training supply: training-bound records only ──────────────


def test_the_supply_counts_only_records_of_games_that_train_whatever_placement_does(
    tmp_path,
):
    """Every budget and copy threshold is sized on this supply.

    Counted over held-out and game-disjoint games too, it planned training
    slots for records the write pass then routed to validation or dropped, and
    gen-2 delivered 82% of what it planned. A game of the candidate pool (a
    draw below ten times the share) or naming a held-out card keeps its
    records for placement instead; rarity still counts every game.
    """
    games = [f"g{i}" for i in range(400)]
    pooled = next(g for g in games if game_disjoint_draw(g) < 0.5)
    training = next(g for g in games if game_disjoint_draw(g) >= 0.5)
    held = next(g for g in games if g not in (pooled, training))
    out = _survey_one(tmp_path, [
        a_record(RecordSpec(record_id="t", game_id=training, kind="rewrite", ability=_BOLT)),
        a_record(RecordSpec(record_id="d", game_id=pooled, kind="rewrite", ability=_BOLT)),
        a_record(
            RecordSpec(record_id="h", game_id=held, kind="rewrite", ability=_BOLT),
            state=a_state_naming("Soul Echo"),
        ),
    ], held_out=held_out_cards({"soul echo"}),
        sidecar_roots=converted_tree(tmp_path, *_BOLT), share=0.05)

    assert sum(out.supply.keyed.values()) == 1
    assert out.rarity.key_records[_BOLT] == 3
    assert {record.game for record in out.candidates} == {pooled, held}
    assert out.games.held_out == {held}


def test_a_random_player_game_trains_unless_it_names_a_held_out_card(tmp_path):
    """FR-059: a random-player game never enters the game-disjoint
    stratum, so one in the pool trains outright; one naming a held-out card is
    a card-disjoint candidate like a Forge-AI game naming one."""
    games = [f"g{i}" for i in range(400)]
    pooled = [g for g in games if game_disjoint_draw(g) < 0.5]
    out = _survey_one(tmp_path, [
        a_record(
            RecordSpec(record_id="p", game_id=pooled[0], kind="rewrite", ability=_BOLT),
            random_player=True,
        ),
        a_record(
            RecordSpec(record_id="h", game_id=pooled[1], kind="rewrite", ability=_BOLT),
            state=a_state_naming("Soul Echo"),
            random_player=True,
        ),
    ], held_out=held_out_cards({"soul echo"}),
        sidecar_roots=converted_tree(tmp_path, *_BOLT), share=0.05)

    assert out.games.random_player == {pooled[0], pooled[1]}
    assert sum(out.supply.keyed.values()) == 1
    assert {record.game for record in out.candidates} == {pooled[1]}


# ── held-out texts ──────────────────────────────────────────


def test_only_a_resolution_counts_a_game_toward_its_held_out_text(tmp_path):
    """The card-disjoint cap admits games gate 1 can score, which are resolutions.

    A decision candidate, an unfired trigger, a rewrite or a cost half acting
    through the text holds nothing gate 1 measures; counted, 616 of 4,814
    admitted gen-2 games held no gate-one record at all.
    """
    roots = converted_tree(tmp_path, *_SECRET, text={_SECRET[0]: _SECRET_TEXT})
    out = _survey_one(tmp_path, [
        a_record(RecordSpec(record_id="r", game_id="g-resolved", ability=_SECRET)),
        a_record(RecordSpec(record_id="t", game_id="g-triggered", kind="trigger", ability=_SECRET)),
    ], held_out=_HOLDOUT, sidecar_roots=roots)

    assert out.games.held_out_text_games == {_SECRET_TEXT: {"g-resolved"}}
    assert out.games.held_out == {"g-resolved", "g-triggered"}


def test_a_training_record_acting_through_a_held_out_text_is_not_supplied(tmp_path):
    """A token printing a held-out template no listed card carries, in a game
    naming no held-out card."""
    token = (ProvenanceKey("tokenscripts/secret_token_1.txt", 0, "spell", 0),)
    roots = converted_tree(
        tmp_path, *token, *_BOLT, text={token[0]: _SECRET_TEXT},
    )
    out = _survey_one(tmp_path, [
        a_record(RecordSpec(record_id="v", game_id="g1", kind="rewrite", ability=token)),
        a_record(RecordSpec(record_id="b", game_id="g1", kind="rewrite", ability=_BOLT)),
    ], held_out=_HOLDOUT, sidecar_roots=roots)

    assert out.games.held_out == set()
    assert [keys for _cell, keys in out.supply.keyed] == [_BOLT]
    assert out.held_out_text_dropped == Counter({"rewrite": 1})


def test_a_game_naming_an_altered_card_printing_a_held_out_text_is_held_out_whole(tmp_path):
    """Acting or only on the board, the altered card's game is held out."""
    altered_card = (ProvenanceKey("altered-card-scripts/secret_altered_1.txt", 0, "spell", 0),)
    roots = converted_tree(
        tmp_path, *altered_card, *_BOLT, text={altered_card[0]: _SECRET_TEXT},
    )
    out = _survey_one(tmp_path, [
        a_record(RecordSpec(record_id="v", game_id="g1", kind="rewrite", ability=altered_card)),
        a_record(RecordSpec(record_id="b", game_id="g1", kind="rewrite", ability=_BOLT)),
        a_record(RecordSpec(record_id="c", game_id="g2", kind="rewrite", ability=_BOLT)),
    ], held_out=_HOLDOUT, sidecar_roots=roots)

    assert out.games.held_out == {"g1"}


# ── the gen-3 survey: tags, inventories, turn actions, closed lists ─


@pytest.fixture(scope="module")
def gen3_survey(tmp_path_factory):
    """The gen-3 fixture surveyed with the real catalogue, every pool game a
    candidate (share 0.1, so the pool is every game)."""
    import shutil

    from effects.infrastructure.rules_catalogue_io import load_heads, load_scenarios
    from tests.unit.effects.builders import GEN3_RECORDS, GEN3_SIDECAR_FOLDERS

    root = tmp_path_factory.mktemp("gen3-survey")
    shutil.copyfile(GEN3_RECORDS, root / GEN3_RECORDS.name)
    heads = load_heads()
    config = SurveyConfig(
        read=ReadConfig(
            records_dir=root, max_events=64, held_out=held_out_cards(), seed=42,
            sidecar_roots={"cardsfolder": GEN3_SIDECAR_FOLDERS[0],
                           "tokenscripts": GEN3_SIDECAR_FOLDERS[1]},
            catalogue=load_scenarios(),
        ),
        heap_cap=200,
        placement=PlacementRule(game_disjoint_share=0.1, keyword_share=0.1,
                                card_disjoint_text_cap=0, seed=42),
        budgeted=frozenset(r for r, e in heads.items() if e.verdict == "trained"),
    )
    return run_survey(root, config=config, workers=1), config


def test_turn_action_records_are_counted_by_subkind_and_nothing_else(gen3_survey):
    """Story 6 acceptance 8: none is kept, classed or supplied."""
    survey, _config = gen3_survey
    totals = survey.totals
    # Each of the fixture's games ends in its marker.
    assert totals.turn_actions == Counter({
        "draw": 7, "untap": 8, "fork_edit": 2, "day_night": 2, "cleanup_discard": 2,
        "lore_counter": 2, "phasing": 2, "game_end": GEN3_FIXTURE_GAMES})
    assert not totals.cut.games
    assert sum(totals.kept.values()) + sum(totals.refusals.by_class.values()) == (
        totals.records - sum(totals.turn_actions.values()))


def test_every_record_is_tagged_and_counted_as_rule_counts_counts_it(gen3_survey):
    survey, _config = gen3_survey
    counts = survey.totals.rule_counts
    assert counts.records == survey.totals.records == GEN3_FIXTURE_RECORDS
    assert counts.counts
    assert {source for (_rule, _polarity, source) in counts.counts} == {
        "forge_ai", "random_player", "aimed", "fork", "refused"}


def test_the_survey_s_rule_counts_are_rule_counts_own_forks_apart(gen3_survey, tmp_path):
    """The manifest's counts and ``rule-counts`` put a probe's, an
    intervention's and a protection fork's record under ``fork`` alike."""
    import shutil

    from effects.application.rule_counts import RuleCountsConfig, count
    from tests.unit.effects.builders import GEN3_RECORDS, GEN3_SIDECAR_FOLDERS

    survey, _config = gen3_survey
    (tmp_path / "records").mkdir()
    shutil.copyfile(GEN3_RECORDS, tmp_path / "records" / GEN3_RECORDS.name)
    counted, _standing = count(RuleCountsConfig(
        records_dir=tmp_path / "records", output=tmp_path / "rule-counts.json",
        rules_dir=Path("rules"), workers=1,
        sidecar_roots={"cardsfolder": GEN3_SIDECAR_FOLDERS[0],
                       "tokenscripts": GEN3_SIDECAR_FOLDERS[1]}))
    # ``rule-counts`` has no refusal rule: what it counts per source, the
    # survey counts under ``refused`` for the records no stratum can hold.
    def per_rule(counts):
        total = Counter()
        for (rule, polarity, _source), n in counts.items():
            total[rule, polarity] += n
        return total

    assert per_rule(survey.totals.rule_counts.counts) == per_rule(counted.counts)


def test_candidates_are_forge_ai_games_with_their_inventories(gen3_survey):
    """Inventories count budgeted rules' rule-test-eligible tags (research R3).
    A random-player game is a candidate only when it names a held-out card."""
    survey, config = gen3_survey
    totals = survey.totals
    candidate_games = {record.game for record in totals.candidates}
    games = totals.games
    assert candidate_games == (games.games - games.random_player) | (
        games.games & games.random_player & games.held_out)
    assert totals.games.random_player
    inventories = dict(totals.inventories)
    assert inventories and set(inventories) <= candidate_games
    assert {rule for inventory in inventories.values() for rule, _ in inventory} <= (
        config.budgeted)


def test_training_records_kept_for_the_budgets_are_tagged(gen3_survey):
    """Only random-player games train outright here; each tagged record of one
    is kept with its tags and the source the rule counts give it: the random
    player, ``aimed`` for a directed fork such a game took, or ``fork`` for a
    probe's, an intervention's or a protection fork's record."""
    survey, _config = gen3_survey
    tagged = survey.totals.tagged
    assert tagged
    assert all(record.tags or record.protection for record in tagged)
    assert {record.source for record in tagged} == {"random_player", "aimed", "fork"}


def test_the_closed_lists_are_what_effects_grant_or_remove(gen3_survey):
    """FR-052, FR-053: ``output_list_survey``' names, unioned over the corpus."""
    from effects.domain.output_list_survey import subtypes_named
    from effects.domain.records import RecordKind
    from effects.infrastructure.shard_io import read_shard
    from tests.unit.effects.builders import GEN3_RECORDS

    survey, _config = gen3_survey
    expected = set()
    for record in read_shard(GEN3_RECORDS):
        if record.kind is not RecordKind.TURN_ACTION:
            expected |= subtypes_named(record)
    assert survey.totals.subtypes <= expected
    assert survey.totals.subtypes


class TestACutGame:
    """A gen-3 game with no game-end marker in its shard was cut (a kill,
    a game that threw): its records are incomplete, and the survey drops it
    whole, counting it."""

    @staticmethod
    def _gen3(record_id: str, game_id: str, **overrides) -> EffectRecord:
        return a_record(
            RecordSpec(record_id=record_id, game_id=game_id, kind="rewrite"), **overrides
        )

    def _shard(self, tmp_path, name: str, records) -> None:
        write_shard(tmp_path / name, records)

    def test_a_game_without_a_marker_reaches_no_tally_and_is_counted(self, tmp_path):
        from tests.unit.effects.record_builders import game_end_marker

        ended = [self._gen3("run.0-a.0", "g1"), self._gen3("run.0-a.1", "g1")]
        cut = [self._gen3("run.0-a.2", "g2"), self._gen3("run.0-a.3", "g2")]
        self._shard(tmp_path, "run.0-a.jsonl.gz", [*ended, game_end_marker(ended[-1]), *cut])

        survey = run_survey(tmp_path, config=a_config(tmp_path), workers=1)
        totals = survey.totals
        assert totals.games.games == {"g1"}
        assert (totals.cut.games, totals.cut.records) == ({"g2"}, 2)
        assert sum(totals.kept.values()) == 2
        assert totals.turn_actions == Counter({"game_end": 1})
        assert totals.records == 5, "every line read, the write pass's bound"
        assert totals.rule_counts.records == 3, "a cut game's records are tagged nowhere"
        assert survey.shard_cut == {"run.0-a.jsonl.gz": frozenset({"g2"})}

    def test_a_marker_counts_in_its_own_shard_alone(self, tmp_path):
        from tests.unit.effects.record_builders import game_end_marker

        first = self._gen3("run.0-a.0", "g1")
        self._shard(tmp_path, "run.0-a.jsonl.gz", [first])
        self._shard(tmp_path, "run.0-b.jsonl.gz", [game_end_marker(first)])
        survey = run_survey(tmp_path, config=a_config(tmp_path), workers=1)
        assert survey.shard_cut == {"run.0-a.jsonl.gz": frozenset({"g1"}),
                                    "run.0-b.jsonl.gz": frozenset()}
