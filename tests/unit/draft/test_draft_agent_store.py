"""Draft-disjoint split + checkpoint round-trip + arch-flag guard (FR-035, FR-039, SC-006)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from draft.application.imitation_examples import (
    DraftExample,
    split_draft_disjoint,
)
from draft.domain.draft_agent_model import DraftAgentConfig, DraftAgentModel
from draft.domain.draft_state import NUM_TYPES
from draft.infrastructure.cli import build_parser
from draft.infrastructure.cli_train_draft_agent import run_train_draft_agent
from draft.infrastructure.draft_agent_store import DraftAgentSnapshot, DraftAgentStore


def _example(draft_index: int) -> DraftExample:
    return DraftExample(
        draft_index=draft_index,
        card_idx=np.zeros(2, dtype=np.int32),
        type_idx=np.array([1, 1], dtype=np.int8),
        packs_ago=np.zeros(2, dtype=np.int8),
        pick_ago=np.zeros(2, dtype=np.int8),
        pack_number=1,
        pick_number=1,
        imitation_active=True,
        target_token=0,
        critic_active=True,
        critic_target=1.0,
    )


def test_split_is_draft_disjoint() -> None:
    # 10 drafts, 3 examples each.
    examples = [_example(i) for i in range(10) for _ in range(3)]
    training_examples, validation_examples = split_draft_disjoint(
        examples, validation_fraction=0.2, seed=42,
    )
    training_ids = {ex.draft_index for ex in training_examples}
    validation_ids = {ex.draft_index for ex in validation_examples}
    assert training_ids.isdisjoint(validation_ids)  # no draft is in both sets
    assert len(validation_ids) == 2                  # 0.2 * 10 distinct ids
    assert len(training_examples) + len(validation_examples) == 30


def test_split_is_deterministic_with_seed() -> None:
    examples = [_example(i) for i in range(10) for _ in range(2)]
    a = split_draft_disjoint(examples, 0.2, seed=42)
    b = split_draft_disjoint(examples, 0.2, seed=42)
    assert {e.draft_index for e in a[1]} == {e.draft_index for e in b[1]}


def test_checkpoint_round_trip_reloads_to_predict(tmp_path: Path) -> None:
    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    store = DraftAgentStore()
    path = tmp_path / "agent.pt"
    store.save_checkpoint(
        DraftAgentSnapshot(
            model, optimizer, epoch=4, best_validation_loss=0.5, config=cfg, critic_mean=2.5,
            critic_std=1.5, training_config={"lr": 1e-3}, lr_decay_count=3,
        ),
        path,
    )

    loaded = store.load_checkpoint(path)
    assert loaded.epoch == 4
    assert loaded.best_validation_loss == 0.5
    assert loaded.critic_mean == 2.5
    assert loaded.critic_std == 1.5
    assert loaded.lr_decay_count == 3
    assert loaded.config.embedding_dim == 8

    reloaded = DraftAgentModel(loaded.config)
    reloaded.load_state_dict(loaded.model_state_dict)
    reloaded.eval()
    n = 5
    with torch.no_grad():
        logits, critic = reloaded(
            torch.randn(1, n, 8),
            torch.randint(0, NUM_TYPES, (1, n)),
            torch.zeros(1, n, dtype=torch.long),
            torch.zeros(1, n, dtype=torch.long),
            torch.ones(1, n, dtype=torch.bool),
            torch.tensor([1]),
            torch.tensor([1]),
        )
    assert logits.shape == (1, n)
    assert critic.shape == (1,)


def test_rl_metadata_round_trip(tmp_path: Path) -> None:
    """RL-produced checkpoints carry rl_metadata (spec 020 FR-019)."""
    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    store = DraftAgentStore()
    path = tmp_path / "gen2.pt"
    rl_metadata = {
        "generation": 2,
        "reference_checkpoint": "models/draft/agent/gen1.pt",
        "algorithm": "reinforce+gae",
        "gae_lambda": 0.95,
        "kl_coef": 0.1,
        "entropy_coef": 0.01,
        "value_weight": 1.0,
        "rollout_temperature": 1.2,
    }
    store.save_checkpoint(
        DraftAgentSnapshot(
            model, optimizer, epoch=2, best_validation_loss=0.3, config=cfg, critic_mean=0.0,
            critic_std=1.0, rl_metadata=rl_metadata, training_config={},
        ),
        path,
    )
    loaded = store.load_checkpoint(path)
    assert loaded.rl_metadata == rl_metadata


def test_rl_metadata_defaults_to_none_for_gen1_checkpoints(tmp_path: Path) -> None:
    """A gen-1 / imitation checkpoint (no rl_metadata) still loads cleanly."""
    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    store = DraftAgentStore()
    path = tmp_path / "gen1.pt"
    store.save_checkpoint(
        DraftAgentSnapshot(
            model, optimizer, epoch=1, best_validation_loss=0.5, config=cfg, critic_mean=0.0,
            critic_std=1.0, training_config={},
        ),
        path,
    )
    loaded = store.load_checkpoint(path)
    assert loaded.rl_metadata is None


def test_a_checkpoint_without_best_validation_loss_is_refused_by_name(tmp_path: Path) -> None:
    from price_predictor.infrastructure.torch_checkpoint import (
        MissingCheckpointEntry,
        save_checkpoint,
    )

    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    path = tmp_path / "old.pt"
    save_checkpoint(
        path,
        {"model_state_dict": model.state_dict(), "epoch": 1, "best_val_loss": 0.7},
        cfg,
    )
    with pytest.raises(MissingCheckpointEntry, match="'best_validation_loss'"):
        DraftAgentStore().load_checkpoint(path)


def test_a_checkpoint_without_training_config_is_refused_by_name(tmp_path: Path) -> None:
    from price_predictor.infrastructure.torch_checkpoint import MissingCheckpointEntry

    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    path = tmp_path / "old.pt"
    DraftAgentStore().save_checkpoint(
        DraftAgentSnapshot(
            model, torch.optim.AdamW(model.parameters()), epoch=1, best_validation_loss=0.5,
            config=cfg, critic_mean=0.0, critic_std=1.0, training_config={},
        ),
        path,
    )
    payload = torch.load(path, weights_only=False)
    del payload["training_config"]
    torch.save(payload, path)
    with pytest.raises(MissingCheckpointEntry, match="'training_config'"):
        DraftAgentStore().load_checkpoint(path)


def test_arch_flags_rejected_with_resume() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["train-draft-agent", "--resume", "x.pt", "--n-layers", "6"],
    )
    assert run_train_draft_agent(args) == 2


def test_resume_and_checkpoint_mutually_exclusive() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["train-draft-agent", "--resume", "a.pt", "--checkpoint", "b.pt"],
    )
    assert run_train_draft_agent(args) == 2


def test_load_model_is_the_saved_agent_in_eval_mode_on_the_device(tmp_path: Path) -> None:
    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    model = DraftAgentModel(cfg)
    store = DraftAgentStore()
    path = tmp_path / "agent.pt"
    store.save_checkpoint(
        DraftAgentSnapshot(
            model, torch.optim.AdamW(model.parameters()), epoch=0, best_validation_loss=0.5,
            config=cfg, critic_mean=0.0, critic_std=1.0, training_config={},
        ),
        path,
    )

    loaded = store.load_model(path, "cpu")

    assert isinstance(loaded, DraftAgentModel)
    assert not loaded.training
    assert loaded.config == cfg
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
        assert loaded.state_dict()[name].device.type == "cpu"
