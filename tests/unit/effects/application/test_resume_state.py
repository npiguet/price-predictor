"""Which settings a resume compares: the recorded flags that fix the model's
shape, and the digests the run recorded; the rest a resume may change, the
training knobs with a warning naming both values."""

from __future__ import annotations

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest

from effects.application import resume_state
from effects.application.resume_state import carry_steps, settings_mismatches, warned_changes
from effects.application.run_context import training_settings
from effects.application.run_settings import free_on_resume, warned_on_resume
from effects.application.train_effect_model import (
    CorpusFacts,
    RunSpec,
    TrainEffectModelConfig,
)
from effects.application.weight_average import WeightAverage
from effects.domain.rule_mask import RuleMask
from effects.infrastructure.effect_model_store import tokenizer_hashes

FLAGS = {spec.name for spec in fields(TrainEffectModelConfig)}


def _settings(config: TrainEffectModelConfig, facts: CorpusFacts | None = None) -> dict:
    return training_settings(
        RunSpec(
            config, facts or CorpusFacts(digest="d"), seed=7,
            tokenizer_hashes=tokenizer_hashes(config.tokenizer_files),
        ),
        api_types=[], param_keys=[],
    )


WARNED = {
    "seed", "rule_mask", "deviance_floor", "ema_epochs", "stratum_weight", "e_noise",
    "value_weight", "keyword_expand_p", "context_dropout", "mlm_weight", "mlm_mask_prob",
    "api_weight", "curriculum_epoch", "curriculum_rewarm_steps", "batch_size",
    "grad_accum", "steps_per_epoch", "shards_per_epoch", "withhold_keyword",
    "lethality_copies",
}


def test_the_flags_a_resume_may_change():
    """The paths are compared by digest or hash; the rest change speed, the
    learning rate's factor, how long the run goes on, or how it trains on."""
    assert free_on_resume(TrainEffectModelConfig) == {
        "epochs", "patience", "lr_scale", "save_every_epoch", "model_output",
        "prefetch_workers", "split_above", "resume", "corpus", "cards_folders",
        "altered_card_scripts",
        "vocab_path", "keyword_definitions", "reports_dir", "control_score_cache", "split_above",
    } | WARNED
    assert warned_on_resume(TrainEffectModelConfig) == WARNED


def test_only_the_flags_that_fix_the_model_s_shape_are_compared():
    compared = set(_settings(TrainEffectModelConfig.unpathed())) & FLAGS
    assert compared - free_on_resume(TrainEffectModelConfig) == {
        "variant", "e_dim", "relation_values", "encoder_layers", "encoder_d_model",
    }


@pytest.mark.parametrize("flag, value", [
    ("relation_values", False), ("e_dim", 128), ("encoder_layers", 2),
    ("encoder_d_model", 128),
])
def test_a_resume_changing_the_model_s_shape_is_a_mismatch(flag, value):
    config = TrainEffectModelConfig.unpathed()
    mismatches = settings_mismatches(
        _settings(config), _settings(replace(config, **{flag: value})),
    )
    assert len(mismatches) == 1 and mismatches[0].startswith(f"{flag}:")


@pytest.mark.parametrize("flag, value", [
    ("rule_mask", RuleMask.SOFT), ("deviance_floor", 0.05), ("ema_epochs", 2.0),
    ("stratum_weight", 0.25), ("curriculum_rewarm_steps", 100), ("e_noise", 0.2),
    ("batch_size", 16), ("grad_accum", 2), ("steps_per_epoch", 10_000),
    ("context_dropout", 0.3),
])
def test_a_resume_changing_a_training_knob_continues_with_a_warning(flag, value):
    config = TrainEffectModelConfig.unpathed()
    saved, current = _settings(config), _settings(replace(config, **{flag: value}))
    assert settings_mismatches(saved, current) == []
    changes = warned_changes(saved, current)
    assert len(changes) == 1 and changes[0].startswith(f"{flag}:")


def test_a_resume_turning_the_api_head_on_or_off_is_refused(monkeypatch):
    """The head is a module only while it trains, so the saved weights and
    this run's would not match."""
    config = TrainEffectModelConfig.unpathed()
    monkeypatch.setattr(resume_state, "require_settings_shape", lambda saved, holder: None)
    run = SimpleNamespace(training_settings=_settings(replace(config, api_weight=0.0)))
    with pytest.raises(resume_state.ResumeMismatchError, match="api_weight"):
        resume_state._require_same_settings(_settings(replace(config, api_weight=0.5)), run)


def test_a_resume_under_twice_the_steps_per_epoch_carries_every_step_count():
    """Each step split in two under --grad-accum 2: the step, the warmup and
    the average's start double, so the schedule and the re-warm stay put."""
    average = WeightAverage({}, rate=0.5, start=0)
    average.start_step = 12_500
    warmups: list[int] = []
    run = SimpleNamespace(
        spec=SimpleNamespace(config=SimpleNamespace(steps_per_epoch=10_000)),
        step=0, average=average, fix_warmup=warmups.append,
    )
    carry_steps({"settings": {"steps_per_epoch": 5_000}, "step": 20_000, "warmup": 5_000}, run)
    assert (run.step, warmups, average.start_step) == (40_000, [10_000], 25_000)


def test_a_free_flag_that_moved_is_no_mismatch():
    config = TrainEffectModelConfig.unpathed()
    assert not settings_mismatches(
        _settings(config), _settings(replace(config, epochs=80, patience=0, lr_scale=0.5)),
    )


def test_a_resume_dropping_the_copies_of_the_run_it_continues_is_warned_of():
    """Recorded only when set, so the saved side alone can hold the key."""
    config = TrainEffectModelConfig.unpathed()
    saved = _settings(replace(config, lethality_copies=3))
    assert "lethality_copies" not in _settings(config)
    assert warned_changes(saved, _settings(config))
    assert warned_changes(_settings(config), saved)
    assert not settings_mismatches(saved, _settings(config))


def test_a_vocabulary_rebuilt_at_the_same_path_is_a_mismatch(tmp_path):
    """Rebuilt at the same size the embedding shapes match, so only the bytes
    say every token id may have moved."""
    vocab, keywords = tmp_path / "vocab.json", tmp_path / "keywords.json"
    vocab.write_text('{"a": 0}')
    keywords.write_text("{}")
    config = TrainEffectModelConfig.unpathed(vocab_path=vocab, keyword_definitions=keywords)
    saved = _settings(config)

    vocab.write_text('{"b": 0}')
    assert any("vocab" in line for line in settings_mismatches(saved, _settings(config)))
    vocab.write_text('{"a": 0}')
    keywords.write_text('{"flying": "x"}')
    assert any(
        "keyword" in line for line in settings_mismatches(saved, _settings(config))
    )


def test_a_resume_against_another_shard_listing_is_a_mismatch():
    """The listing sits outside the manifest's digest, so a rebuilt corpus
    with the same decisions still moves the shards a resume would train on."""
    config = TrainEffectModelConfig.unpathed()

    def settings(listing_digest: str) -> dict:
        return _settings(config, CorpusFacts(digest="d", shards_digest=listing_digest))

    saved = settings("listing-a")
    assert settings_mismatches(saved, settings("listing-a")) == []
    mismatches = settings_mismatches(saved, settings("listing-b"))
    assert [line.split(":")[0] for line in mismatches] == ["corpus_shards_digest"]


def test_a_resume_without_a_seed_takes_the_one_the_resume_file_holds(tmp_path, monkeypatch):
    from effects.application import resume_state

    monkeypatch.setattr(resume_state, "load_resume_state", lambda d: {"settings": {"seed": 99}})
    config = TrainEffectModelConfig.unpathed(resume=True, model_output=tmp_path)
    assert resume_state.run_seed(config) == 99
    assert resume_state.run_seed(replace(config, seed=5)) == 5


def test_a_fresh_run_without_a_seed_draws_one(tmp_path):
    from effects.application import resume_state

    config = TrainEffectModelConfig.unpathed(model_output=tmp_path)
    assert isinstance(resume_state.run_seed(config), int)


def _built_run(monkeypatch, tmp_path):
    """A loop over a stand-in preparer at the smallest encoder, and its run."""
    from types import SimpleNamespace

    from effects.application.run_context import build_run
    from effects.domain.input_layout import SlotKind
    from tests.unit.effects.training_builders import make_cpu_training_loop

    loop = make_cpu_training_loop(
        monkeypatch, encoder_layers=1, encoder_d_model=8, model_output=tmp_path,
    )
    return loop, build_run(loop.spec, SimpleNamespace(
        tokenizer=SimpleNamespace(vocab_size=8),
        surface_spec=SimpleNamespace(widths=dict.fromkeys(SlotKind, 4)),
        api_types=[], param_keys=[],
    ), device=loop.device)


def test_a_compiled_run_keeps_the_parameter_names_checkpoints_hold(monkeypatch, tmp_path):
    """A run on the GPU compiles its modules in place, so a checkpoint and a
    resume file of a compiled run load into an uncompiled one and back."""
    from effects.application.run_context import compile_modules

    _loop, run = _built_run(monkeypatch, tmp_path)
    names = {"encoder": list(run.encoder.state_dict()),
             "predictor": list(run.predictor.state_dict())}
    compile_modules(run.encoder, run.predictor)
    assert run.encoder._compiled_call_impl is not None
    assert run.predictor._compiled_call_impl is not None
    assert list(run.encoder.state_dict()) == names["encoder"]
    assert list(run.predictor.state_dict()) == names["predictor"]


def test_a_checkpoint_records_the_settings_the_resume_file_holds(monkeypatch, tmp_path):
    """One record of the run's settings: what a checkpoint
    holds is what a resume compares."""
    from effects.application import resume_state

    loop, run = _built_run(monkeypatch, tmp_path)
    written = {}
    monkeypatch.setattr(
        resume_state, "save_resume_state", lambda directory, state: written.update(state),
    )
    resume_state.save_resume(run, 1)
    assert loop._checkpoint(1, run).training_settings == written["settings"]


def test_a_resume_file_recording_the_settings_in_the_old_shape_is_refused(
    monkeypatch, tmp_path,
):
    """No backward compatibility: refused by name, never compared key by key."""
    from effects.application import resume_state
    from effects.infrastructure.effect_model_store import ResumeMismatchError

    _loop, run = _built_run(monkeypatch, tmp_path)
    state = _written_state(monkeypatch, run)
    state["settings"] = {name: value for name, value in run.training_settings.items()
                         if name != "settings_shape"}
    monkeypatch.setattr(resume_state, "load_resume_state", lambda d: state)
    with pytest.raises(ResumeMismatchError, match="settings_shape"):
        resume_state.restore_resume(run)


def _written_state(monkeypatch, run) -> dict:
    """What ``save_resume`` writes for ``run``, kept in memory."""
    from effects.application import resume_state

    written = {}
    with monkeypatch.context() as patch:
        patch.setattr(
            resume_state, "save_resume_state", lambda directory, state: written.update(state),
        )
        resume_state.save_resume(run, 1)
    return written


def test_a_resume_file_holds_every_member_and_the_predictor_under_its_name(
    monkeypatch, tmp_path,
):
    from effects.application.resume_state import RESUME_MEMBERS

    _loop, run = _built_run(monkeypatch, tmp_path)
    state = _written_state(monkeypatch, run)
    assert list(state) == list(RESUME_MEMBERS)
    assert state["predictor"].keys() == run.predictor.state_dict().keys()


def test_a_resume_file_holding_the_predictor_under_another_name_is_refused_by_name(
    monkeypatch, tmp_path,
):
    """No backward compatibility: a ``resume.pt`` whose predictor weights sit
    under ``model`` is refused naming both keys (``ResumeMismatchError``, which
    ``train-effect-model`` exits 1 on), before any weight is loaded."""
    from effects.application import resume_state
    from effects.infrastructure.effect_model_store import ResumeMismatchError

    _loop, run = _built_run(monkeypatch, tmp_path)
    state = _written_state(monkeypatch, run)
    state["model"] = state.pop("predictor")
    monkeypatch.setattr(resume_state, "load_resume_state", lambda d: state)
    with pytest.raises(ResumeMismatchError, match=(
        r"The resume file holds no predictor \(it holds model, which this code does not read\)"
    )):
        resume_state.restore_resume(run)
