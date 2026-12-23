"""End-to-end smoke test for gen-2 RL fine-tuning (spec 020, US1 independent test).

Trains one tiny on-policy corpus for a single epoch from a tiny reference
checkpoint (CPU, faked card embeddings) and asserts the candidate checkpoint is
written with RL metadata and a finite RL objective on the validation set.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from draft.application.train_draft_agent.rl import TrainDraftAgentRLConfig, TrainDraftAgentRLUseCase
from draft.domain.agent_model import DraftAgentConfig, DraftAgentModel
from draft.domain.draft_record import Booster, Drafter, DraftRecord
from draft.infrastructure.draft_agent_store import DraftAgentSnapshot, DraftAgentStore
from draft.infrastructure.draft_record_io import format_record_line
from tests.draft_checkpoints import unbeatable_best

pytestmark = pytest.mark.integration

DIM = 8  # concat_width 24 is divisible by the default 8 heads


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Train on the CPU, whatever the machine has."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _write_embeddings(cards_path: Path, names: Iterable[str]) -> None:
    """The stored embedding of each card, under its first letter."""
    rng = np.random.default_rng(0)
    (cards_path / "d").mkdir(parents=True)
    for name in names:
        np.savez(cards_path / "d" / f"{name}.npz",
                 embedding=rng.standard_normal(DIM).astype(np.float32))


def _write_corpus(path: Path, n_drafts: int) -> list[str]:
    """``n_drafts`` tiny drafts at ``path``; the names of their cards."""
    lines, names = [], []
    for d in range(n_drafts):
        drafters = [Drafter("gen-k", [], 2.0 + d), Drafter("forge-full", [], 1.0)]
        boosters = [
            Booster("TST", [f"d{d}_k{k}_{j}" for j in range(4)]) for k in range(2)
        ]
        rec = DraftRecord(f"draft{d}", "run", "2026-06-14T00:00:00Z", drafters, boosters)
        lines.append(format_record_line(rec))
        names.extend(card for booster in boosters for card in booster.picks)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return names


@pytest.fixture
def config(tmp_path: Path) -> TrainDraftAgentRLConfig:
    """One epoch over six tiny drafts from a tiny gen-1 reference checkpoint."""
    cfg = DraftAgentConfig(embedding_dim=DIM, packs=1, P=4)
    model = DraftAgentModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ref_path = tmp_path / "gen1.pt"
    DraftAgentStore().save_checkpoint(
        DraftAgentSnapshot(
            model, optimizer, epoch=0, best_validation_loss=0.0, config=cfg, critic_mean=1.5,
            critic_std=1.0, training_config={},
        ),
        ref_path,
    )

    corpus = tmp_path / "drafts-gen1.jsonl"
    _write_embeddings(tmp_path / "cards", _write_corpus(corpus, n_drafts=6))

    return TrainDraftAgentRLConfig(
        checkpoint=ref_path,
        drafts_path=corpus,
        cards_path=tmp_path / "cards",
        checkpoint_dir=tmp_path / "models" / "draft" / "agent",
        learner_agents=("gen-k",),
        rollout_temperature=1.0,
        epochs=1,
        validation_fraction=0.34,        # 6 drafts → 2 validation, 4 training
        batch_size=4,
        evals_per_epoch=1,
    )


def test_rl_training_writes_gen2_checkpoint(config: TrainDraftAgentRLConfig) -> None:
    result = TrainDraftAgentRLUseCase().execute(config)

    assert result.generation == 2
    assert result.best_path is not None
    assert np.isfinite(result.best_validation_loss)

    loaded = DraftAgentStore().load_checkpoint(result.best_path)
    assert loaded.rl_metadata is not None
    assert loaded.rl_metadata["generation"] == 2
    assert loaded.rl_metadata["algorithm"] == "reinforce+gae"
    assert loaded.rl_metadata["rollout_temperature"] == 1.0
    # Critic standardization is inherited from the reference (research D7).
    assert loaded.critic_mean == 1.5
    # latest.pt is also written.
    assert (config.checkpoint_dir / "latest.pt").exists()


def test_a_resumed_run_without_a_new_best_names_no_best_checkpoint(
    config: TrainDraftAgentRLConfig, capsys,
) -> None:
    """It inherits the best loss of the run it continues, whose own file holds that best."""
    TrainDraftAgentRLUseCase().execute(config)
    latest = config.checkpoint_dir / "latest.pt"
    unbeatable_best(latest)
    capsys.readouterr()

    result = TrainDraftAgentRLUseCase().execute(replace(config, checkpoint=None, resume=latest))

    assert result.best_path is None
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert last_line.endswith("; best checkpoint: none written by this run (generation 2)")
