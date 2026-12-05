"""The checkpoint contract.

A checkpoint has to describe the model *as trained*, not as remembered: its
split, the vocabulary and keyword files it actually read, and the keyword it was
trained without. Everything the evaluator does rests on reading those back
rather than recomputing them against a corpus that has grown since.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from effects.domain.ability_encoder import AbilityEncoderConfig
from effects.domain.aux_heads import TRAINING_ONLY_MODULES
from effects.domain.baselines import (
    Baseline,
)
from effects.domain.checkpoint_layout import INPUT_LAYOUT, INPUT_LAYOUT_KEY, layout_settings
from effects.domain.effect_predictor import EffectPredictor, EffectPredictorConfig
from effects.domain.settings_shape import SETTINGS_SHAPE, SETTINGS_SHAPE_KEY
from effects.domain.split_provenance import SplitProvenance
from effects.domain.tokenizer_files import TokenizerFiles
from effects.infrastructure.effect_model_store import (
    EffectCheckpoint,
    EffectModelStore,
    HashMismatchError,
    SplitMismatchError,
    content_hash,
    filter_training_only,
    inference_files,
    load_effect_checkpoint,
    require_same_split,
    tokenizer_hashes,
    verify_hashes,
)

_PREDICTOR_CONFIG = EffectPredictorConfig(
    global_features=8, act_features=6, player_features=10, card_features=12,
    ability_features=7, e_dim=4, vocab_size=32, n_api_types=5, n_param_keys=7,
    d_model=16, n_layers=1, n_heads=2, ff_dim=32,
)
_ENCODER_CONFIG = AbilityEncoderConfig(
    vocab_size=32, e_dim=4, d_model=16, n_layers=1, n_heads=2, ff_dim=32,
)


def _provenance(files, **overrides) -> SplitProvenance:
    vocab, keywords = files
    defaults = {
        "held_out_cards": ("Serra Angel",),
        "card_disjoint_games": ("g1", "g2"),
        "game_disjoint_games": ("g3",),
        "vocab_path": str(vocab),
        "keyword_definitions_path": str(keywords),
        "vocab_hash": content_hash(vocab),
        "keyword_definitions_hash": content_hash(keywords),
        "withheld_keyword": "cascade",
    }
    defaults.update(overrides)
    return SplitProvenance(**defaults)


def _checkpoint(files, **overrides) -> EffectCheckpoint:
    torch.manual_seed(0)
    model = EffectPredictor(_PREDICTOR_CONFIG)
    defaults = {
        "encoder_config": _ENCODER_CONFIG,
        "predictor_config": _PREDICTOR_CONFIG,
        "encoder_state": {"token_embedding.weight": torch.zeros(32, 16)},
        "predictor_state": model.state_dict(),
        "provenance": _provenance(files),
        "training_settings": {**layout_settings(), SETTINGS_SHAPE_KEY: SETTINGS_SHAPE},
    }
    defaults.update(overrides)
    return EffectCheckpoint(**defaults)


def test_two_saves_in_one_second_keep_both_checkpoints(tmp_path, files, monkeypatch):
    """A fast epoch under --save-every-epoch saves twice in one second."""
    from datetime import UTC, datetime

    import effects.infrastructure.effect_model_store as store_module

    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 29, 12, 0, 0, tzinfo=UTC)

    monkeypatch.setattr(store_module, "datetime", _Frozen)
    store = EffectModelStore(tmp_path / "effect-model")
    saved = [store.save(_checkpoint(files)).name for _ in range(3)]
    assert saved == ["20261029-120000.pt", "20261029-120000-1.pt", "20261029-120000-2.pt"]


class TestSplitRoundTrip:
    def test_the_split_survives_a_save_and_load(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        loaded = store.load()
        assert loaded.provenance == _provenance(files)

    def test_the_withheld_keyword_is_checkpoint_state_not_a_flag(
        self, tmp_path, files,
    ):
        """The zero-shot check must measure the model that was trained."""
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        assert store.load().provenance.withheld_keyword == "cascade"

    def test_a_run_that_withheld_nothing_records_none(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(
            files, provenance=_provenance(files, withheld_keyword=None),
        ))
        assert store.load().provenance.withheld_keyword is None

    def test_the_corpus_provenance_comes_back(self, tmp_path, files):
        """FR-147: a `--corpus` run's manifest path and digest are checkpoint
        state, the same as the split and the vocabulary hashes above."""
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files, provenance=_provenance(
            files, corpus_path="output/effects/corpus", corpus_digest="abc123",
        )))
        provenance = store.load().provenance
        assert provenance.corpus_path == "output/effects/corpus"
        assert provenance.corpus_digest == "abc123"


class TestCorpusProvenance:
    """FR-147: a checkpoint pins the curated corpus it read.

    A rebuild is a different split, so scoring the gates against the rebuilt
    one would score them partly on games the model trained on — the same
    failure the held-out ``game_id`` sets exist to prevent, arriving through
    the corpus instead of the split.
    """

    def test_split_provenance_round_trips_the_corpus_and_holdout_it_read(self):
        """The holdout flags too (FR-134): a depleted corpus is composed
        against them, and a run inheriting the split must be able to tell."""
        original = SplitProvenance(
            corpus_path="output/effects/corpus", corpus_digest="abc123",
            holdout_permille=20, holdout_max_carriers=8,
        )
        restored = SplitProvenance.from_dict(original.as_dict())
        assert restored == original

    def test_a_provenance_missing_a_member_is_refused(self):
        recorded = SplitProvenance().as_dict()
        del recorded["corpus_digest"]
        with pytest.raises(KeyError, match="corpus_digest"):
            SplitProvenance.from_dict(recorded)

    def test_stored_lists_read_back_as_tuples(self):
        stored = json.loads(json.dumps(SplitProvenance(
            held_out_cards=("Shock",), card_disjoint_games=("g1",), holdout_permille=20,
        ).as_dict()))
        assert isinstance(stored["held_out_cards"], list)
        provenance = SplitProvenance.from_dict(stored)
        assert provenance.held_out_cards == ("Shock",)
        assert provenance.card_disjoint_games == ("g1",)
        assert provenance.holdout_permille == 20


class TestHashChecking:
    def test_matching_hashes_pass(self, files):
        vocab, keywords = files
        verify_hashes(_provenance(files), TokenizerFiles(vocab, keywords))

    def test_a_changed_vocabulary_fails_fast(self, files):
        vocab, keywords = files
        provenance = _provenance(files)
        vocab.write_text("[PAD]\n[UNK]\ndifferent\n", encoding="utf-8")
        with pytest.raises(HashMismatchError, match="vocabulary"):
            verify_hashes(provenance, TokenizerFiles(vocab, keywords))

    def test_a_changed_keyword_file_fails_fast(self, files):
        vocab, keywords = files
        provenance = _provenance(files)
        keywords.write_text('{"Flying": {}}', encoding="utf-8")
        with pytest.raises(HashMismatchError, match="keyword definitions"):
            verify_hashes(provenance, TokenizerFiles(vocab, keywords))

    def test_the_error_names_both_hashes(self, files):
        vocab, keywords = files
        provenance = _provenance(files)
        vocab.write_text("changed", encoding="utf-8")
        with pytest.raises(HashMismatchError) as excinfo:
            verify_hashes(provenance, TokenizerFiles(vocab, keywords))
        assert provenance.vocab_hash[:12] in str(excinfo.value)

    def test_a_missing_file_hashes_as_empty_rather_than_raising(self, tmp_path):
        assert content_hash(tmp_path / "absent.json") == ""

    def test_a_keyword_file_absent_then_and_present_now_is_a_mismatch(self, files):
        """A run recorded with no keyword file cannot vouch for one now."""
        vocab, keywords = files
        with pytest.raises(HashMismatchError, match="keyword definitions"):
            verify_hashes(
                SplitProvenance(vocab_hash=content_hash(vocab)),
                TokenizerFiles(vocab, keywords),
            )

    def test_a_keyword_file_absent_then_and_absent_now_passes(self, files):
        vocab, _ = files
        verify_hashes(
            SplitProvenance(vocab_hash=content_hash(vocab)),
            TokenizerFiles(vocab, None),
        )

    def test_a_keyword_file_present_then_and_missing_now_is_a_mismatch(self, files):
        vocab, keywords = files
        provenance = _provenance(files)
        keywords.unlink()
        with pytest.raises(HashMismatchError, match="keyword definitions"):
            verify_hashes(provenance, TokenizerFiles(vocab, keywords))


class TestVariantIsolation:
    def test_a_matching_variant_checkpoint_is_accepted(self, tmp_path, files):
        main = _checkpoint(files)
        variant = _checkpoint(files, variant=Baseline.IDENTITY)
        require_same_split(
            main, variant, main_path=tmp_path / "a.pt", baseline_path=tmp_path / "b.pt",
        )

    def test_a_different_split_fails_fast_naming_both(self, tmp_path, files):
        main = _checkpoint(files)
        variant = _checkpoint(
            files, variant=Baseline.IDENTITY,
            provenance=_provenance(files, game_disjoint_games=("g9",)),
        )
        with pytest.raises(SplitMismatchError) as excinfo:
            require_same_split(
                main, variant,
                main_path=tmp_path / "main.pt", baseline_path=tmp_path / "var.pt",
            )
        assert "main.pt" in str(excinfo.value)
        assert "var.pt" in str(excinfo.value)

    def test_a_different_vocabulary_hash_fails_fast(self, tmp_path, files):
        main = _checkpoint(files)
        variant = _checkpoint(
            files, variant=Baseline.IDENTITY,
            provenance=_provenance(files, vocab_hash="deadbeef"),
        )
        with pytest.raises(SplitMismatchError, match="vocabulary"):
            require_same_split(
                main, variant,
                main_path=tmp_path / "a.pt", baseline_path=tmp_path / "b.pt",
            )

    def test_a_different_keyword_definition_hash_fails_fast(self, tmp_path, files):
        main = _checkpoint(files)
        variant = _checkpoint(
            files, variant=Baseline.IDENTITY,
            provenance=_provenance(files, keyword_definitions_hash="deadbeef"),
        )
        with pytest.raises(SplitMismatchError, match="keyword definitions"):
            require_same_split(
                main, variant,
                main_path=tmp_path / "a.pt", baseline_path=tmp_path / "b.pt",
            )

    def test_a_different_held_out_card_list_fails_fast(self, tmp_path, files):
        main = _checkpoint(files)
        variant = _checkpoint(
            files, variant=Baseline.IDENTITY,
            provenance=_provenance(files, held_out_cards=("Shock",)),
        )
        with pytest.raises(SplitMismatchError):
            require_same_split(
                main, variant,
                main_path=tmp_path / "a.pt", baseline_path=tmp_path / "b.pt",
            )


class TestTrainingOnlyHeadsAreFiltered:
    def test_the_saved_artifact_carries_no_training_only_head(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        keys = store.load().predictor_state.keys()
        for name in TRAINING_ONLY_MODULES:
            assert not any(key.startswith(f"{name}.") for key in keys), name

    def test_the_shipped_heads_survive(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        keys = store.load().predictor_state.keys()
        for name in ("per_entity_head", "created_objects_head", "verdict_head"):
            assert any(key.startswith(f"{name}.") for key in keys), name

    def test_the_trunk_survives(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        assert any(k.startswith("trunk.") for k in store.load().predictor_state)

    def test_filtering_leaves_an_unrelated_key_alone(self):
        state = {"trunk.weight": 1, "mlm_head.weight": 2, "mlm_headache": 3}
        filtered = filter_training_only(state)
        assert "trunk.weight" in filtered
        assert "mlm_head.weight" not in filtered
        assert "mlm_headache" in filtered  # prefix match is on "mlm_head."


class TestStoreFiles:
    def test_a_save_writes_a_timestamp_and_refreshes_latest(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        path = store.save(_checkpoint(files))
        assert path.exists()
        assert store.latest_path().read_bytes() == path.read_bytes()
        assert path.name != "latest.pt"

    def test_loading_a_missing_checkpoint_says_what_to_run(self, tmp_path):
        store = EffectModelStore(tmp_path / "never-trained")
        with pytest.raises(FileNotFoundError, match="train-effect-model"):
            store.load()

    def test_the_configs_round_trip(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        loaded = store.load()
        assert loaded.predictor_config == _PREDICTOR_CONFIG
        assert loaded.encoder_config == _ENCODER_CONFIG


class TestExtraRoundTrip:
    """The identity baseline's ``e`` lives in an embedding table, not in the
    encoder. A checkpoint that dropped it would reload as random vectors and
    hand gate 1 a margin nobody earned — and gate 1 blocks shipping."""

    def test_a_variants_extra_payload_survives_a_round_trip(
        self, tmp_path, files,
    ):
        from effects.application.surface_batching import IdentityTable

        table = IdentityTable(["flying", "trample"], 4)
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(replace(
            _checkpoint(files),
            variant=Baseline.IDENTITY,
            extra={"identity_table": table.state()},
        ))
        loaded = IdentityTable.from_state(store.load().extra["identity_table"])
        assert loaded.texts == table.texts
        assert torch.equal(loaded.embedding.weight, table.embedding.weight)

    def test_a_checkpoint_with_no_extra_loads_an_empty_one(
        self, tmp_path, files,
    ):
        store = EffectModelStore(tmp_path / "effect-model")
        store.save(_checkpoint(files))
        assert store.load().extra == {}


class TestInferenceFiles:
    """Resolving an inference command's files and hash-checking them is one
    call, so no inference command can resolve its files and forget to verify
    them (FR-097)."""

    def _saved(self, tmp_path, files):
        store = EffectModelStore(tmp_path / "effect-model")
        return load_effect_checkpoint(store.save(_checkpoint(files)))

    def test_the_files_default_to_what_the_checkpoint_recorded(self, tmp_path, files):
        checkpoint = self._saved(tmp_path, files)
        assert inference_files(checkpoint) == TokenizerFiles(*files)
        assert checkpoint.provenance.withheld_keyword == "cascade"

    def test_an_explicit_path_overrides_the_recorded_one(self, tmp_path, files):
        _vocab, keywords = files
        chosen = tmp_path / "copy-vocab.txt"
        chosen.write_bytes(files[0].read_bytes())
        resolved = inference_files(self._saved(tmp_path, files), vocab=chosen)
        assert resolved == TokenizerFiles(chosen, keywords)

    def test_a_file_that_moved_since_training_is_refused(self, tmp_path, files):
        checkpoint = self._saved(tmp_path, files)
        files[0].write_text("[PAD]\nextra\n", encoding="utf-8")
        with pytest.raises(HashMismatchError):
            inference_files(checkpoint)

    def test_an_override_is_still_hash_checked(self, tmp_path, files):
        """Overriding to a different file must fail, not silently re-encode."""
        other = tmp_path / "other-keywords.json"
        other.write_text('{"flying": "x"}', encoding="utf-8")
        with pytest.raises(HashMismatchError):
            inference_files(self._saved(tmp_path, files), keywords=other)

    def test_the_hashes_a_run_records_are_the_ones_it_is_checked_against(self, files):
        hashes = tokenizer_hashes(TokenizerFiles(*files))
        provenance = replace(_provenance(files), **hashes)
        assert provenance == _provenance(files)
        verify_hashes(provenance, TokenizerFiles(*files))


class TestTheInputLayout:
    """Every loader goes through the store, so its one check refuses an
    earlier layout everywhere (FR-045, M1)."""

    @pytest.mark.parametrize("settings", [{}, {INPUT_LAYOUT_KEY: "gen-2"}])
    def test_a_checkpoint_recording_another_layout_or_none_is_refused(
        self, tmp_path, files, settings,
    ):
        from effects.domain.checkpoint_layout import CheckpointLayoutError
        from effects.infrastructure.effect_model_store import load_effect_checkpoint

        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files, training_settings=settings))
        with pytest.raises(CheckpointLayoutError, match=INPUT_LAYOUT):
            store.load()
        with pytest.raises(CheckpointLayoutError):
            load_effect_checkpoint(store.latest_path())

    def test_a_reordered_vocabulary_is_refused_by_its_name(self, tmp_path, files, monkeypatch):
        """Two event types swapped keep every width, so only the recorded
        order tells the checkpoint written under them from one this code
        reads."""
        from effects.domain import checkpoint_layout
        from effects.domain.checkpoint_layout import CheckpointLayoutError

        registry = dict(checkpoint_layout.LAYOUT_VOCABULARIES)
        first, second, *rest = registry["event_types"]
        registry["event_types"] = (second, first, *rest)
        monkeypatch.setattr(checkpoint_layout, "LAYOUT_VOCABULARIES", tuple(registry.items()))
        reordered = layout_settings()
        monkeypatch.undo()
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files, training_settings=reordered))
        with pytest.raises(CheckpointLayoutError, match="another event_types order"):
            store.load()

    def test_a_checkpoint_recording_no_vocabulary_digest_is_refused(self, tmp_path, files):
        """Written before the stamp existed, it is refused by the stamp's name,
        never read with this code's order assumed."""
        from effects.domain.checkpoint_layout import CheckpointLayoutError

        settings = {**layout_settings()}
        settings.pop("event_types_digest", None)
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files, training_settings=settings))
        with pytest.raises(CheckpointLayoutError, match="records no event_types digest"):
            store.load()


class TestSweepSettings:
    """What a checkpoint records of its sweep flags and roots (FR-059, FR-061, FR-063)."""

    def test_the_sweep_flags_and_roots_round_trip(self, tmp_path, files):
        """Spec Story 5 scenario 6: unit, size, noise ratio, value weight."""
        encoder = AbilityEncoderConfig(vocab_size=32, e_dim=4, d_model=32, n_layers=2)
        settings = {"e_noise": 0.2, "value_weight": 0.05, "mlm_weight": 0.1,
                    "mlm_mask_prob": 0.15, "api_weight": 0.05,
                    "api_types": ["Draw"], "param_keys": ["NumCards"],
                    **layout_settings(), SETTINGS_SHAPE_KEY: SETTINGS_SHAPE}
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(
            files, encoder_config=encoder,
            provenance=_provenance(files),
            cards_folders=("output/old-cardsfolder", "output/old-tokenscripts"),
            training_settings=settings,
        ))
        loaded = store.load()
        assert (loaded.encoder_config.n_layers, loaded.encoder_config.d_model) == (2, 32)
        assert loaded.encoder_config.ff_dim == 128  # follows d_model x 4
        assert loaded.training_settings == settings
        assert loaded.cards_folders == (
            "output/old-cardsfolder", "output/old-tokenscripts",
        )


class TestGen3Checkpoint:
    """The fields data-model.md § EffectCheckpoint adds."""

    def test_the_gen3_fields_round_trip(self, tmp_path, files):
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(
            files, best_control_score=0.42,
            rule_map_digest="map", selection_set_digest="set",
            loss_denominators={"floor": 0.04, "values": {}},
        ))
        loaded = store.load()
        assert loaded.best_control_score == 0.42
        assert (loaded.rule_map_digest, loaded.selection_set_digest) == ("map", "set")
        assert loaded.loss_denominators == {"floor": 0.04, "values": {}}
        # Each under its own name, never in ``extra``.
        assert loaded.extra == {}

    def test_a_checkpoint_is_scored_under_the_flags_its_settings_record(self, tmp_path, files):
        """One accessor for the reporting half, never a default."""
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files, training_settings={
            **_checkpoint(files).training_settings,
            "rule_mask": "soft", "stratum_weight": 0.25, "deviance_floor": 0.05,
        }))
        assert tuple(store.load().scored_under()) == ("soft", 0.25, 0.05)

    def test_a_checkpoint_recording_its_settings_in_the_old_shape_is_refused(
        self, tmp_path, files,
    ):
        """No backward compatibility: settings recorded as anything but
        one dict are refused by name on load."""
        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files, training_settings=layout_settings()))
        with pytest.raises(ValueError, match="settings_shape"):
            store.load()

    def test_the_relation_tables_layout_rides_the_training_settings(self, tmp_path, files):
        from effects.domain.checkpoint_layout import RELATION_TARGET_INDICES_KEY

        store = EffectModelStore(tmp_path)
        store.save(_checkpoint(files))
        settings = store.load().training_settings
        assert settings["relation_types_digest"] == layout_settings()["relation_types_digest"]
        assert RELATION_TARGET_INDICES_KEY in settings
