"""A draft-agent checkpoint holds the whole run, reads back without unpickling code, and
names the entry it lacks."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
import torch

from draft.application.train_draft_agent.imitation import TrainDraftAgentConfig
from draft.application.train_draft_agent.online import TrainDraftAgentOnlineConfig
from draft.application.train_draft_agent.rl import TrainDraftAgentRLConfig
from draft.domain.agent_model import CriticScale
from draft.infrastructure.agent_checkpoints import RunCheckpoints, load_agent, load_checkpoint
from run_files.torch_checkpoint import MissingCheckpointEntry
from tests.unit.draft.agent_files import run_checkpoints, save_agent, small_agent, stored


def _same_weights(left: torch.nn.Module, right: torch.nn.Module) -> bool:
    ours, theirs = left.state_dict(), right.state_dict()
    return ours.keys() == theirs.keys() and all(torch.equal(ours[k], theirs[k]) for k in ours)


def test_a_checkpoint_reads_back_what_the_run_saved(tmp_path):
    files = run_checkpoints(tmp_path, small_agent(), CriticScale(2.5, 1.5), lr=1e-3)
    loaded = load_checkpoint(files.save_latest(4, 0.5, 3, {"generation": 2}))
    assert (loaded.next_epoch, loaded.best_validation_loss) == (5, 0.5)
    assert loaded.critic_scale == CriticScale(2.5, 1.5)
    assert (loaded.lr_decay_count, loaded.generation) == (3, 2)
    assert loaded.config == small_agent().config
    assert loaded.training_config == {"lr": 1e-3, "checkpoint_dir": str(tmp_path)}
    assert loaded.optimizer_state["param_groups"][0]["lr"] == 1e-3


def test_an_imitation_checkpoint_is_the_first_generation(tmp_path):
    assert load_checkpoint(save_agent(tmp_path)).generation == 1


def test_the_model_is_built_once_with_the_stored_weights(tmp_path):
    loaded = load_checkpoint(save_agent(tmp_path, small_agent(seed=3)))
    assert loaded.model is loaded.model
    assert _same_weights(loaded.model, small_agent(seed=3))


def test_reading_the_entries_draws_nothing_from_the_torch_rng(tmp_path):
    """The command reads a resumed run's flags before the run seeds and builds."""
    path = save_agent(tmp_path)
    before = torch.get_rng_state()
    load_checkpoint(path)
    assert torch.equal(torch.get_rng_state(), before)


def test_a_frozen_copy_does_not_follow_the_trained_model(tmp_path):
    loaded = load_checkpoint(save_agent(tmp_path, small_agent(seed=3)))
    copy = loaded.frozen_copy()
    assert not copy.training and not any(p.requires_grad for p in copy.parameters())
    with torch.no_grad():
        for parameter in loaded.model.parameters():
            parameter.add_(1.0)
    assert _same_weights(copy, small_agent(seed=3))
    assert all(p.requires_grad for p in loaded.model.parameters())


def test_an_agent_loaded_for_play_is_in_eval_mode_on_the_device(tmp_path):
    agent = load_agent(save_agent(tmp_path, small_agent(seed=3)), "cpu")
    assert not agent.training
    assert _same_weights(agent, small_agent(seed=3))


# --- the files of one run ---------------------------------------------------------------

def test_latest_and_best_are_each_one_file_rewritten(tmp_path):
    files = run_checkpoints(tmp_path / "run", small_agent())
    for epoch in (0, 1):
        files.save_latest(epoch, 0.5, 0)
        best = files.save_best(epoch, 0.5, 0)
    assert {path.name for path in (tmp_path / "run").iterdir()} == {"latest.pt", best.name}
    assert best != files.latest_path
    assert load_checkpoint(best).next_epoch == load_checkpoint(files.latest_path).next_epoch == 2


def test_a_snapshot_is_named_for_the_moment_and_has_no_validation_loss(tmp_path):
    files = run_checkpoints(tmp_path, small_agent())
    best = files.save_snapshot(7, 1, {"generation": 3}, best=True)
    plain = files.save_snapshot(7, 1, {"generation": 3})
    assert best.name.startswith("best_") and not plain.name.startswith("best_")
    assert stored(plain)["best_validation_loss"] == float("inf")
    assert stored(plain)["rl_metadata"] == {"generation": 3}


# --- every trainer's file is readable, whatever its flags hold --------------------------

_COMMON = {"cards_path": Path("cards"), "card_embeddings_path": Path("cache")}
_CONFIGS = {
    "imitation": lambda run: TrainDraftAgentConfig(
        drafts_path=Path("d.jsonl"), checkpoint_dir=run, resume=Path("r.pt"), **_COMMON),
    "rl": lambda run: TrainDraftAgentRLConfig(
        drafts_path=Path("d.jsonl"), checkpoint_dir=run, learner_agents=("gen-2",),
        critic_corpus=(Path("a.jsonl"), Path("b.jsonl")), **_COMMON),
    "online": lambda run: TrainDraftAgentOnlineConfig(
        checkpoint_dir=run, scorer_checkpoint=Path("s.pt"), output_path=Path("d.jsonl"),
        worker_log_dir=run / "logs", frozen={"gen-1": Path("g.pt")}, mix=[("gen-3", 4)],
        agent_temperatures={"gen-3": 2.0}, **_COMMON),
}


def _plain(value) -> bool:
    if isinstance(value, dict):
        return all(_plain(item) for item in value.values())
    if isinstance(value, list):
        return all(_plain(item) for item in value)
    return value is None or type(value) in (str, int, float, bool)


@pytest.mark.parametrize("trainer", sorted(_CONFIGS))
def test_a_trainer_s_flags_are_recorded_in_plain_types(trainer, tmp_path):
    """A weights-only load refuses a ``Path``, which a nested flag can hide."""
    config, model = _CONFIGS[trainer](tmp_path), small_agent()
    files = RunCheckpoints(
        config, model, torch.optim.AdamW(model.parameters()), CriticScale(0.0, 1.0))
    recorded = load_checkpoint(files.save_latest(0, 0.5, 0)).training_config
    assert recorded.keys() == {field.name for field in fields(config)}
    assert _plain(recorded)
    assert recorded["card_embeddings_path"] == "cache"


def test_the_critic_corpora_of_a_resumed_run_read_back_as_paths_text(tmp_path):
    config, model = _CONFIGS["rl"](tmp_path), small_agent()
    files = RunCheckpoints(
        config, model, torch.optim.AdamW(model.parameters()), CriticScale(0.0, 1.0))
    recorded = load_checkpoint(files.save_latest(0, 0.5, 0)).training_config
    assert recorded["critic_corpus"] == ["a.jsonl", "b.jsonl"]


# --- refusals ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", [
    "model_state_dict", "optimizer_state_dict", "epoch", "best_validation_loss",
    "critic_mean", "critic_std", "training_config", "lr_decay_count",
])
def test_a_checkpoint_missing_an_entry_is_refused_by_name(entry, tmp_path):
    path = save_agent(tmp_path)
    payload = stored(path)
    del payload[entry]
    torch.save(payload, path)
    with pytest.raises(MissingCheckpointEntry, match=f"'{entry}'.*train-draft-agent"):
        load_checkpoint(path)


def test_a_run_from_another_checkpoint_records_the_architecture_it_trains(tmp_path):
    """The architecture flags are refused beside ``--checkpoint``, so the config holds their
    defaults, whatever the checkpoint's agent is."""
    model = small_agent(ff_dim=24)
    config = _CONFIGS["imitation"](tmp_path)
    assert (config.n_layers, config.ff_dim) != (1, 24)
    files = RunCheckpoints(
        config, model, torch.optim.AdamW(model.parameters()), CriticScale(0.0, 1.0))
    recorded = load_checkpoint(files.save_latest(0, 0.5, 0)).training_config
    assert (recorded["n_layers"], recorded["n_heads"], recorded["ff_dim"]) == (1, 2, 24)
    assert recorded["drafts_path"] == "d.jsonl"
