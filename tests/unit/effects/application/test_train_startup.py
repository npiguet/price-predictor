"""What ``train-effect-model`` says before it starts stepping (FR-088b, FR-146).

The startup line sizes the holdout by ability texts, which the split is keyed
on, as well as by the cards that carry them.
"""

from __future__ import annotations

import functools
import logging
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from effects.application.closed_list_check import ClosedListMismatchError
from effects.application.tokenizer_inputs import KeywordDefinitionsError
from effects.application.train_effect_model import (
    CorpusFacts,
    HoldoutMismatchError,
    MissingTrainingInputError,
    TrainEffectModelConfig,
    run,
)
from effects.domain.corpus_manifest import ClassCounts, CorpusManifest, CuratedShard
from effects.domain.effect_head_layout import PER_ENTITY_FIELDS
from effects.domain.sampling import SAMPLING_CLASSES, SamplingClass
from effects.domain.selection_set import (
    SelectionSet,
    SelectionSetError,
    selection_set_path,
)
from effects.domain.shard_generation import UnacceptedGenerationError
from effects.infrastructure.converted_trees import SourceTrees
from effects.infrastructure.corpus_store import CorpusStore
from effects.infrastructure.curated_shards import CorpusShardsError
from effects.infrastructure.selection_set_store import write_selection_set
from effects.infrastructure.shard_io import write_shard
from tests.unit.effects.file_builders import write_vocabulary

#: Three texts ``text_is_held_out`` selects at the default permille, found by
#: search: the trainer recomputes the holdout from its sidecars at startup and
#: refuses a corpus whose recorded texts it cannot reproduce (FR-041).
_HELD_OUT_TEXTS = (
    "SP$ Bespoke | Weird$ bz", "SP$ Bespoke | Weird$ cl", "SP$ Bespoke | Weird$ du",
)
_CARD_TEXTS = {
    "Lightning Bolt": [_HELD_OUT_TEXTS[0], _HELD_OUT_TEXTS[1]],
    "Shock": [_HELD_OUT_TEXTS[2]],
    "Grizzly Bears": ["SP$ Bespoke | Weird$ aa"],
}


def _card_tree(root):
    """A converted tree whose holdout recomputes to ``_HELD_OUT_TEXTS``."""
    from effects.domain.provenance import ProvenanceKey, ProvenanceSidecar, SidecarLine
    from effects.infrastructure.sidecar_io import sidecar_path_for
    from tests.unit.effects.file_builders import write_sidecar

    for name, texts in _CARD_TEXTS.items():
        stem = name.lower().replace(" ", "_")
        script = f"cardsfolder/{stem[0]}/{stem}.txt"
        path = root / stem[0] / f"{stem}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"name: {name}\n", encoding="utf-8")
        write_sidecar(ProvenanceSidecar(card=name, script_file=script, lines=tuple(
            SidecarLine(line_index=i, line_kind="spell",
                        provenance=(ProvenanceKey(script, 0, "spell", i),), script_text=text,
                        prose_offset=0)
            for i, text in enumerate(texts)
        )), sidecar_path_for(path))
    return root


@functools.cache
def _card_tree_digest() -> str:
    """The sidecar digest of :func:`_card_tree`, which names its files by
    relative path and size alone: the manifest's, so the trainer reads the
    config's tree as the one the corpus was built against."""
    with tempfile.TemporaryDirectory() as root:
        tree = _card_tree(Path(root) / "cardsfolder")
        return SourceTrees.of((tree,)).converted_sidecar_digest()


#: The survey's per-rule counts, as a gen-3 build writes them (FR-066).
_RULE_COUNTS = {"records": 2, "rules": {"702.2": {"fires": {"forge_ai": 1}}}}


def _manifest(**overrides) -> CorpusManifest:
    fields = dict(
        seed=1, surface="script", vocab_path="models/effects/vocab-script.txt",
        altered_card_scripts="", holdout_permille=20, holdout_max_carriers=8,
        text_cap=0, card_disjoint_text_cap=0,
        training_records=1, class_mix={}, delivered_mix={},
        held_out_cards=("Lightning Bolt", "Shock"),
        held_out_texts=_HELD_OUT_TEXTS,
        card_disjoint_games=("cg",), game_disjoint_games=("gg",),
        rarity={}, sources=(), per_class={},
        per_stratum={"gate-one": 4096}, unique_texts={}, shortfall={},
        rule_counts=_RULE_COUNTS, rule_map_digest="map-digest",
        shards={"training": (CuratedShard(name="t.jsonl.gz", records=1),)},
        sidecar_digest=_card_tree_digest(),
    )
    fields.update(overrides)
    return CorpusManifest(**fields)


@pytest.fixture
def make_record(make_record):
    """The shared builder's records as gen-3: the trainer reads gen-3 shards
    alone (FR-020)."""
    def build(*args, **overrides):
        return make_record(*args, **{"generation": 3, **overrides})

    return build


@pytest.fixture
def corpus(tmp_path, make_record):
    """A curated dataset with just enough on disk for ``run`` to reach the loop."""
    store = CorpusStore(tmp_path / "corpus")
    store.training_dir.mkdir(parents=True)
    store.samples_dir.mkdir(parents=True)
    write_shard(store.training_dir / "t.jsonl.gz",
                [make_record(record_id="t0", game_id="tg")])
    for stratum in ("card-disjoint", "game-disjoint"):
        write_shard(store.sample_path(stratum),
                    [make_record(record_id=stratum, game_id=stratum)])
    store.save(_manifest())
    return store


def _frozen(corpus_digest: str) -> SelectionSet:
    """An empty selection set frozen for ``corpus_digest``: what ``run``
    looks for is the file, not what it holds."""
    return SelectionSet(corpus_digest=corpus_digest, r=4, halves={}, probes={},
                        probe_kinds={}, grids={}, rule_tests={}, deviance_samples={},
                        standard_errors={}, left_out={})


def _freeze(store: CorpusStore, directory: Path) -> Path:
    """Write the selection set frozen for ``store``'s manifest as it now is."""
    digest = store.load().digest()
    write_selection_set(selection_set_path(directory, digest), _frozen(digest))
    return directory


@pytest.fixture
def reports(corpus, tmp_path):
    """The reports directory, holding the selection set frozen for ``corpus``."""
    return _freeze(corpus, tmp_path / "reports")


def _keyword_file(tmp_path) -> Path:
    path = tmp_path / "keyword-definitions.json"
    path.write_text('{"Flying": {}}', encoding="utf-8")
    return path


@pytest.fixture
def config(corpus, tmp_path, reports):
    return TrainEffectModelConfig.unpathed(
        corpus=str(corpus.directory),
        cards_folders=(_card_tree(tmp_path / "cardsfolder"),),
        vocab_path=write_vocabulary(tmp_path / "vocab-script.txt", "script"),
        keyword_definitions=_keyword_file(tmp_path),
        reports_dir=reports,
    )


@pytest.fixture(autouse=True)
def started(monkeypatch):
    """Stop at the loop's door: these tests are about what ``run`` logs and
    hands the loop. Yields every loop that reached it."""
    from effects.application import training_loop

    loops = []

    def execute(self):
        loops.append(self)
        return 0

    monkeypatch.setattr(training_loop.TrainingLoop, "execute", execute)
    return loops


def test_the_startup_line_counts_held_out_texts_not_only_cards(config, caplog):
    """The split is keyed on ability texts; cards are what carries them.

    A line reporting only the card count says nothing about the population
    gate 1 is scored over.
    """
    with caplog.at_level(logging.INFO):
        assert run(config) == 0

    assert "3 held-out ability text(s) on 2 card(s)" in caplog.text


def test_a_corpus_without_training_shards_is_refused(corpus, config, started):
    (corpus.training_dir / "t.jsonl.gz").unlink()
    corpus.save(_manifest(shards={"training": ()}))
    _freeze(corpus, config.reports_dir)
    with pytest.raises(MissingTrainingInputError, match="No training shards under"):
        run(config)
    assert not started


def test_a_corpus_without_validation_samples_is_refused(corpus, config, started):
    corpus.sample_path("game-disjoint").unlink()
    with pytest.raises(MissingTrainingInputError, match="has no validation samples"):
        run(config)
    assert not started


# ── the shards the manifest lists ─────────────────────────


def test_an_extra_training_shard_is_refused_by_name_before_any_step(
    corpus, config, started, make_record,
):
    """A stale shard of an earlier build may hold games now in validation."""
    write_shard(corpus.training_dir / "shard-00009.jsonl.gz",
                [make_record(record_id="stale", game_id="gg")])
    with pytest.raises(CorpusShardsError, match="training: shard-00009.jsonl.gz is not listed"):
        run(config)
    assert not started


def test_a_missing_training_shard_is_refused_by_name(corpus, config, started):
    (corpus.training_dir / "t.jsonl.gz").unlink()
    write_shard(corpus.training_dir / "u.jsonl.gz", [])
    with pytest.raises(CorpusShardsError, match="training: t.jsonl.gz is listed but absent"):
        run(config)
    assert not started


def test_a_resized_training_shard_is_refused_with_both_counts(
    corpus, config, started, make_record,
):
    write_shard(corpus.training_dir / "t.jsonl.gz", [
        make_record(record_id="t0", game_id="tg"), make_record(record_id="t1", game_id="tg"),
    ])
    with pytest.raises(
        CorpusShardsError, match=r"training: t.jsonl.gz holds 2 record\(s\), the manifest 1",
    ):
        run(config)
    assert not started


def test_a_shard_in_a_validation_stratum_the_manifest_does_not_list_is_refused(
    corpus, config, started, make_record,
):
    stratum = corpus.directory / "validation" / "game-disjoint"
    write_shard(stratum / "shard-00001.jsonl.gz", [make_record(record_id="v", game_id="gg")])
    with pytest.raises(
        CorpusShardsError, match="game-disjoint: shard-00001.jsonl.gz is not listed",
    ):
        run(config)
    assert not started


def test_a_manifest_listing_no_shards_is_refused_as_built_before_the_listing(
    corpus, config, started,
):
    corpus.save(_manifest(shards={}))
    _freeze(corpus, config.reports_dir)
    with pytest.raises(CorpusShardsError, match="lists no shards"):
        run(config)
    assert not started


def test_a_leftover_parts_directory_is_never_read(corpus, config, started, make_record):
    write_shard(corpus.parts_dir / "training" / "p.jsonl.gz",
                [make_record(record_id="old", game_id="gg")])
    assert run(config) == 0
    assert started[-1].training_shards == [corpus.training_dir / "t.jsonl.gz"]


def test_a_manifest_without_per_rule_counts_is_refused(corpus, config, started):
    """FR-066: the rule mask and the control score read the rules the build
    counted; a manifest with none is a corpus no gen-3 build wrote."""
    corpus.save(_manifest(rule_counts={}))
    with pytest.raises(MissingTrainingInputError, match="no per-rule counts"):
        run(config)
    assert not started


def test_a_corpus_without_a_frozen_selection_set_is_refused(corpus, config, started, reports):
    """E1, contracts/cli.md: the control score reads the set frozen for the
    corpus's digest; without one there is nothing to select a checkpoint by."""
    for path in reports.glob("selection-set-*.json"):
        path.unlink()
    with pytest.raises(SelectionSetError, match="no selection set"):
        run(config)
    assert not started


def test_a_selection_set_frozen_for_another_corpus_is_refused(corpus, config, started, reports):
    digest = corpus.load().digest()
    path = selection_set_path(reports, digest)
    path.unlink()  # a writer never replaces a frozen set by another
    write_selection_set(path, _frozen("another corpus"))
    with pytest.raises(SelectionSetError, match="frozen against corpus digest another"):
        run(config)
    assert not started


def test_the_loop_is_handed_the_frozen_set_and_a_reader_of_each_stratum(
    corpus, config, started,
):
    assert run(config) == 0
    selection = started[-1].selection
    assert selection.selection.corpus_digest == corpus.load().digest()
    assert selection.digest == selection.selection.computed_digest()
    assert sorted(selection.strata) == ["card-disjoint", "game-disjoint"]
    assert started[-1].spec.facts.selection_set_digest == selection.digest


def _write_older_shard(path, record, *, generation) -> None:
    """``record`` as an older ``generation`` wrote it."""
    import gzip
    import json

    from effects.infrastructure.record_codec import record_to_dict
    from tests.unit.effects.builders import as_older_generation

    data = as_older_generation(record_to_dict(record), generation)
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write(json.dumps(data) + "\n")


def test_a_gen2_record_is_refused_naming_its_generation(corpus, config, started, make_record):
    _write_older_shard(corpus.training_dir / "t.jsonl.gz",
                       make_record(record_id="t0", game_id="tg"), generation="gen-2")
    for stratum in ("card-disjoint", "game-disjoint"):
        _write_older_shard(corpus.sample_path(stratum),
                           make_record(record_id=stratum, game_id=stratum),
                           generation="gen-2")
    with pytest.raises(UnacceptedGenerationError, match="the record is gen-2"):
        run(config)
    assert not started


def test_the_loop_reads_the_corpus_through_the_manifests_facts(corpus, config, started):
    assert run(config) == 0
    facts = started[-1].spec.facts
    manifest = corpus.load()
    selection = started[-1].selection
    assert facts == replace(CorpusFacts.of(manifest), selection_set_digest=selection.digest)
    assert facts.split.card_disjoint_games == frozenset({"cg"})
    assert facts.split.game_disjoint_games == frozenset({"gg"})
    assert facts.gate_one_records == 4096
    assert facts.digest == manifest.digest()
    assert facts.rule_map_digest == "map-digest"


# ── the keyword file and the tokenizer hashes ─────────────


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_missing_keyword_file_is_refused_before_any_step(config, started):
    config.keyword_definitions.unlink()
    with pytest.raises(KeywordDefinitionsError, match="json: no file at that path"):
        run(config)
    assert not started


def test_a_keyword_file_the_manifest_does_not_digest_is_refused(corpus, config, started):
    corpus.save(_manifest(keyword_definitions_digest="0" * 64))
    _freeze(corpus, config.reports_dir)
    with pytest.raises(KeywordDefinitionsError, match="keyword_definitions_digest"):
        run(config)
    assert not started


def test_a_keyword_file_the_manifest_digests_is_accepted(corpus, config, started):
    corpus.save(_manifest(keyword_definitions_digest=_sha(config.keyword_definitions)))
    _freeze(corpus, config.reports_dir)
    assert run(config) == 0
    assert started


def test_a_manifest_without_a_digest_has_nothing_to_compare_and_is_warned_of(
    config, started, caplog,
):
    """A corpus built with no keyword table records none."""
    with caplog.at_level(logging.WARNING):
        assert run(config) == 0
    assert "records no keyword_definitions_digest" in caplog.text


def test_a_file_rewritten_during_the_run_is_recorded_with_the_hash_it_had_at_load(
    config, started,
):
    original = _sha(config.keyword_definitions)
    assert run(config) == 0
    spec = started[-1].spec
    config.keyword_definitions.write_text('{"Flying": {"formatter": "x"}}', encoding="utf-8")
    provenance = spec.facts.provenance(config, spec.tokenizer_hashes)
    assert provenance.keyword_definitions_hash == original
    assert _sha(config.keyword_definitions) != original


# ── the altered-card tree ──────────────────────────────────────────────


def test_an_unset_altered_card_tree_is_the_one_the_corpus_was_built_against(
    corpus, config, started, caplog,
):
    """Evaluation takes it from the manifest; a training run that did not
    would read every altered-card ability the build kept as no text."""
    corpus.save(_manifest(altered_card_scripts="output/effects/altered-card-scripts"))
    _freeze(corpus, config.reports_dir)
    with caplog.at_level(logging.INFO):
        assert run(config) == 0
    assert started[-1].config.altered_card_scripts == Path("output/effects/altered-card-scripts")
    assert "the corpus manifest's" in caplog.text


def test_a_named_altered_card_tree_wins_over_the_manifests(corpus, config, started, caplog):
    corpus.save(_manifest(altered_card_scripts="output/effects/altered-card-scripts"))
    _freeze(corpus, config.reports_dir)
    config.altered_card_scripts = Path("elsewhere")
    with caplog.at_level(logging.INFO):
        assert run(config) == 0
    assert started[-1].config.altered_card_scripts == Path("elsewhere")
    assert "elsewhere (--altered-card-scripts)" in caplog.text


def test_no_altered_card_tree_is_read_when_neither_names_one(config, started, caplog):
    with caplog.at_level(logging.INFO):
        assert run(config) == 0
    assert started[-1].config.altered_card_scripts is None
    assert "No altered-card tree" in caplog.text


# ── encoder size and sidecar roots (FR-061, FR-062, FR-063b) ─────────────


def _control_score_error(detail: str):
    """FR-068c: an epoch's component with nothing to score."""
    from effects.application.control_items import ControlScoreError

    return ControlScoreError("card-disjoint", "selection", "grids", detail)


def _train_args(tmp_path, *extra: str):
    from tests.unit.effects.cli_args import parse_cli

    return parse_cli(["train-effect-model", "--corpus", str(tmp_path), *extra])


def test_the_encoder_size_flags_default_to_four_and_256(tmp_path):
    args = _train_args(tmp_path)
    assert (args.encoder_layers, args.encoder_d_model) == (4, 256)
    assert (args.e_noise, args.value_weight) == (0.1, 0.05)


def test_a_width_not_divisible_by_the_head_count_is_refused_before_training(
    tmp_path, monkeypatch, caplog,
):
    """Spec Story 5 scenario 7."""
    from effects.application import train_effect_model
    from effects.infrastructure import cli

    started = []
    monkeypatch.setattr(train_effect_model, "run", lambda config: started.append(1))
    args = _train_args(tmp_path, "--encoder-d-model", "250")
    with caplog.at_level(logging.ERROR):
        assert cli.run_train_effect_model(args) == 1
    assert not started
    assert "not divisible" in caplog.text


@dataclass(frozen=True)
class _TrainCli:
    """What a ``train-effect-model`` CLI test touches: the corpus directory the
    arguments name, the patcher that swaps ``run`` and the log it reads."""

    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    caplog: pytest.LogCaptureFixture

    def exit_code_when_run_refuses(self, kind) -> int:
        """The CLI's exit code when ``run`` raises ``kind("refused for the test")``."""
        from effects.application import train_effect_model
        from effects.infrastructure import cli

        def refuse(config):
            raise kind("refused for the test")

        self.monkeypatch.setattr(train_effect_model, "run", refuse)
        with self.caplog.at_level(logging.ERROR):
            return cli.run_train_effect_model(_train_args(self.tmp_path))


@pytest.fixture
def train_cli(tmp_path, monkeypatch, caplog):
    return _TrainCli(tmp_path, monkeypatch, caplog)


def _operator_error(failure: str):
    """The exception class (or builder) a failure name stands for."""
    from effects.application import train_effect_model
    from effects.infrastructure import effect_model_store

    return {
        "MissingTrainingInputError": train_effect_model.MissingTrainingInputError,
        "HoldoutMismatchError": train_effect_model.HoldoutMismatchError,
        "UnacceptedGenerationError": UnacceptedGenerationError,
        "ValidationGameInTrainingError": train_effect_model.ValidationGameInTrainingError,
        "ResumeMismatchError": effect_model_store.ResumeMismatchError,
        "SelectionSetError": SelectionSetError,
        "ControlScoreError": _control_score_error,
        "FileNotFoundError": FileNotFoundError,
    }[failure]


@pytest.mark.parametrize("failure, code", [
    ("MissingTrainingInputError", 1),
    ("HoldoutMismatchError", 1),
    ("UnacceptedGenerationError", 1),
    ("ValidationGameInTrainingError", 1),
    ("ResumeMismatchError", 1),
    ("SelectionSetError", 1),
    ("ControlScoreError", 1),
    ("FileNotFoundError", 1),
])
def test_an_operator_error_out_of_training_exits_with_its_code(train_cli, failure, code):
    """A refused corpus, a resume under other settings, and a missing manifest
    or resume file end in one logged line, not a traceback."""
    assert train_cli.exit_code_when_run_refuses(_operator_error(failure)) == code
    assert "refused for the test" in train_cli.caplog.text


@pytest.mark.parametrize(
    "shape", [{"encoder_d_model": 250}, {"encoder_d_model": 0}, {"encoder_layers": 0}],
)
def test_the_config_refuses_an_encoder_shape_it_cannot_build(shape):
    with pytest.raises(ValueError, match="--encoder"):
        TrainEffectModelConfig.unpathed(**shape)


def test_the_size_flags_reach_the_trainers_config(tmp_path):
    from effects.infrastructure.cli import config_from_args

    config = config_from_args(TrainEffectModelConfig, _train_args(
        tmp_path, "--encoder-layers", "6", "--encoder-d-model", "384",
        "--value-weight", "0.2", "--e-noise", "0.05",
    ))
    assert (config.encoder_layers, config.encoder_d_model) == (6, 384)
    assert (config.value_weight, config.e_noise) == (0.2, 0.05)


def test_a_kept_aside_tree_resolves_the_keys_of_its_original(tmp_path):
    """Stage 0 reads one stage's sidecars from a copy while the next reconverts."""
    import shutil
    from pathlib import Path

    from effects.domain.provenance import ProvenanceKey
    from tests.unit.effects.batch_builders import make_preparer

    fixture = Path(__file__).parents[3] / "fixtures" / "effects" / "gen3-sidecars"
    kept = tmp_path / "old-cardsfolder"
    shutil.copytree(fixture / "cardsfolder", kept)
    script_file = next(
        path.relative_to(kept).as_posix() for path in sorted(kept.rglob("*.provenance.json"))
    ).replace(".provenance.json", ".txt")
    key = ProvenanceKey(f"cardsfolder/{script_file}", 0, "static", 0)
    config = TrainEffectModelConfig.unpathed(corpus=str(tmp_path), cards_folders=(kept,))

    trainer = make_preparer(tmp_path, cards_folders=(kept,)).sidecars
    for sidecars in (trainer, config.source_trees.sidecar_cache()):
        assert sidecars.path_for(key.script_file).parent.parent == kept
        sidecars.resolution_of(key)  # neither raises nor reports no tree


# ── the holdout recompute (FR-041, FR-042) ─────────────────────────


def test_a_recomputed_holdout_that_disagrees_is_refused(corpus, config):
    corpus.save(_manifest(held_out_texts=("SP$ Bespoke | Weird$ du",)))
    _freeze(corpus, config.reports_dir)
    with pytest.raises(HoldoutMismatchError, match="recomputed"):
        run(config)


def test_a_gen1_shard_among_gen3_ones_is_refused_naming_it(corpus, config, make_record):
    """FR-033: refused before any record is read."""
    (corpus.training_dir / "t.jsonl.gz").unlink()
    corpus.save(_manifest(shards={"training": (CuratedShard("gen1.jsonl.gz", 1),)}))
    _freeze(corpus, config.reports_dir)
    _write_older_shard(corpus.training_dir / "gen1.jsonl.gz",
                       make_record(record_id="old", game_id="og"),
                       generation="gen-1")
    with pytest.raises(UnacceptedGenerationError,
                       match=r"gen1\.jsonl\.gz, line 1: the record is gen-1"):
        run(config)


def test_a_manifest_naming_a_subtype_the_closed_lists_lack_is_refused(corpus, config, started):
    """``notasubtype`` is a subtype a record's effects change that Forge does not know and no
    output column holds, so training on it would read the change as "none
    gained"; the refusal names it and the script that regenerates the lists."""
    corpus.save(_manifest(subtypes=("golem", "notasubtype"), keywords=("flying", "notakeyword")))
    with pytest.raises(
            ClosedListMismatchError, match="SUBTYPES_CHANGED lacks notasubtype") as refused:
        run(config)
    assert "KEYWORDS_CHANGED lacks notakeyword" in str(refused.value)
    assert "scan_output_vocabularies.py" in str(refused.value)
    assert not started


def test_a_manifest_whose_lists_the_module_covers_is_trained_on(
    corpus, config, started, reports,
):
    corpus.save(_manifest(subtypes=("golem",), keywords=("flying", "hexproof")))
    _freeze(corpus, reports)
    assert run(config) == 0



# ── the record classes the run trains ─────────────────────


def _counted(*classes: str) -> dict[str, ClassCounts]:
    return {name: ClassCounts(read=5, kept=5, dropped_by_cap=0, unique_texts=1)
            for name in classes}


def _trained_fields(loop) -> set[str]:
    """Every field some epoch of the loop's run trains."""
    from effects.application.run_context import epoch_fields

    return {spec.name for fields in epoch_fields(loop.spec).values() for spec in fields}


#: The fields only a ``playability-legality`` record supervises.
_LEGALITY_ONLY = frozenset(
    spec.name for spec in PER_ENTITY_FIELDS
    if spec.supervised_by == {SamplingClass.PLAYABILITY_LEGALITY}
)


def test_a_manifest_with_no_legality_record_leaves_the_legality_fields_untrained(
    corpus, config, started, caplog,
):
    """The classes that fix every epoch's field set are the manifest's
    training counts, not the validation samples': a class the
    manifest counts no training record of trains none of the fields only it
    supervises, and the run says so naming the manifest."""
    others = [name for name in SAMPLING_CLASSES if name is not SamplingClass.PLAYABILITY_LEGALITY]
    corpus.save(_manifest(per_class=_counted(*others)))
    _freeze(corpus, config.reports_dir)
    with caplog.at_level(logging.WARNING):
        assert run(config) == 0

    assert started[-1].spec.facts.trained_classes == frozenset(others)
    assert _LEGALITY_ONLY and not _LEGALITY_ONLY & _trained_fields(started[-1])
    named = f"{corpus.manifest_path} counts no training record of playability-legality"
    assert named in caplog.text


def test_a_manifest_counting_every_class_trains_the_legality_fields(
    corpus, config, started, caplog,
):
    corpus.save(_manifest(per_class=_counted(*SAMPLING_CLASSES)))
    _freeze(corpus, config.reports_dir)
    with caplog.at_level(logging.WARNING):
        assert run(config) == 0

    assert _LEGALITY_ONLY <= _trained_fields(started[-1])
    assert "counts no training record" not in caplog.text
