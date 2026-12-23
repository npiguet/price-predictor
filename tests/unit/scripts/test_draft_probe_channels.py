"""d1's arms and placebo table: every model sees the same edits, and each block
is read against the placebo ladder at its own size."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from draft_probes import d1_channels as d1
from draft_probes import probe_lib as pl

from draft.domain.agent_model import DraftAgentConfig, DraftAgentModel
from draft.domain.pick_state import TYPE_PACK, TYPE_POOL, RawPickState
from tests.unit.draft.agent_files import save_agent, small_agent


def _sample(n_pool: int) -> pl.PickSample:
    types = [TYPE_POOL] * n_pool + [TYPE_PACK] * 2
    n = len(types)
    state = RawPickState(np.arange(n, dtype=np.int32), np.asarray(types, np.int8),
                         np.zeros(n, np.int8), np.zeros(n, np.int8), 1, 1, n - 1)
    return pl.PickSample("d0", 0, "gen4", "TST", state, ["a", "b"], "b")


def test_every_model_gets_placebo_arms_that_blank_the_same_random_tokens():
    samples = [_sample(30) for _ in range(5)]

    def blanked(arms):
        return [[np.flatnonzero(apply(s).card_idx == 99).tolist() for s in samples]
                for _, apply in arms]

    first, second = blanked(d1.placebo_arms(99)), blanked(d1.placebo_arms(99))
    assert first == second
    assert [len(cells[0]) for cells in first] == [1, 2, 5, 10, 20, 30, 30, 30]


def test_every_arm_has_a_distinct_name_and_the_placebo_ladder_comes_last():
    names = [name for name, _ in d1.arms(0)]
    assert len(set(names)) == len(names)
    assert names[:len(d1.ARMS)] == [name for name, _ in d1.ARMS]
    assert names[len(d1.ARMS):] == [f"placebo k={k}" for k in d1.PLACEBO_KS]
    assert set(d1.IDENTITY_ARM.values()) <= set(names)


def test_a_block_is_read_against_the_placebo_ladder_at_its_own_size():
    def arm(name, flip):
        return {"arm": name, "flip_by_pack": dict.fromkeys(d1.PACKS, flip)}

    arms = ([arm(d1.IDENTITY_ARM[b], 0.3) for b in d1.BLOCKS]
            + [arm("placebo k=10", 0.1), arm("placebo k=20", 0.3)])
    sizes = dict.fromkeys(d1.PACKS, {"POOL": 5.0, "PASSED": 15.0, "TAKEN": 40.0})
    rows = d1.placebo_table({"gen4": {"arms": arms}}, sizes)
    first = [(r["block"], r["placebo_flip"], r["ratio"]) for r in rows if r["pack"] == 1]
    assert first == [("POOL", 0.05, 6.0), ("PASSED", 0.2, 1.5), ("TAKEN", 0.3, 1.0)]
    assert [r["pack"] for r in rows] == [1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_a_checkpoint_without_training_config_ends_the_probe_with_exit_2(tmp_path: Path, capsys):
    from run_files.torch_checkpoint import save_checkpoint

    cfg = DraftAgentConfig(embedding_dim=8, packs=3, P=15)
    path = tmp_path / "old.pt"
    save_checkpoint(path, {
        "model_state_dict": DraftAgentModel(cfg).state_dict(), "optimizer_state_dict": {},
        "epoch": 1,
        "best_validation_loss": 0.7, "critic_mean": 0.0, "critic_std": 1.0,
        "lr_decay_count": 0,
    }, cfg)
    with pytest.raises(SystemExit) as exit_:
        pl.load_agent(path, "cpu")
    assert exit_.value.code == 2
    assert "'training_config'" in capsys.readouterr().err


def test_the_probes_load_an_agent_a_trainer_saved(tmp_path: Path):
    model, config = pl.load_agent(save_agent(tmp_path, small_agent()), "cpu")
    assert not model.training
    assert config == small_agent().config
