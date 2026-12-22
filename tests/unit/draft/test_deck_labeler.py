"""Batched pod labeling matches per-drafter labeling (perf path for generate-draft-data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from draft.application.generate_draft_data import (
    GenerateDraftDataConfig,
    _label_pools,
    build_labeler,
)
from sealed.domain.deck_picker import DeckPicker, DeckPickerConfig
from tests.unit.sealed.checkpoint_files import (
    TINY_SCORER,
    save_picker_checkpoint,
    save_scorer_checkpoint,
    tiny_scorer,
)

_DIM = TINY_SCORER.d_model


class _AnyCard:
    """Converted cards that know every name: a random embedding (IS_LAND=0, so
    a nonland card) and no card text."""

    embeddings_dir = Path("cards")

    def __init__(self) -> None:
        self._tbl: dict[str, np.ndarray] = {}

    def embedding(self, name: str) -> np.ndarray:
        if name not in self._tbl:
            v = np.random.randn(_DIM).astype(np.float32)
            v[-32] = 0.0  # IS_LAND flag off
            self._tbl[name] = v
        return self._tbl[name].copy()

    def text(self, name: str):
        return None


@pytest.fixture
def lab(tmp_path):
    """The labeler ``build_labeler`` makes over a tiny picker and scorer."""
    torch.manual_seed(0)
    np.random.seed(0)
    save_scorer_checkpoint(tmp_path / "scorer.pt", tiny_scorer())
    save_picker_checkpoint(
        tmp_path / "picker.pt",
        DeckPicker(DeckPickerConfig(embedding_dim=_DIM, n_heads=8, n_layers=2)),
    )
    config = GenerateDraftDataConfig(
        output_path=tmp_path / "drafts.jsonl", n_drafts=1, agent_mix=[],
        scorer_checkpoint=tmp_path / "scorer.pt", picker_checkpoint=tmp_path / "picker.pt",
        cards_path=tmp_path, build_method="picker", worker_log_dir=tmp_path,
    )
    return build_labeler(config, locator=_AnyCard())


def test_batched_picker_matches_per_pool(lab) -> None:
    pools = [
        [f"p0_{i}" for i in range(45)],   # normal draft pool
        [f"p1_{i}" for i in range(30)],   # shorter
        ["only", "two"],                  # < 23 -> failed build
        [f"p3_{i}" for i in range(60)],   # longer (padding stress)
    ]
    single = [lab.build_and_score(p) for p in pools]
    batched = lab.build_and_score_many(pools)

    assert len(batched) == len(pools)
    assert [deck for deck, _ in batched] == [deck for deck, _ in single]  # identical picks
    for (_, single_score), (_, batched_score) in zip(single, batched):
        _assert_same_score(single_score, batched_score)


def _assert_same_score(single: float | None, batched: float | None) -> None:
    """Both builds failed (no score), or both scored within 1e-4."""
    if single is None:
        assert batched is None
        return
    assert batched is not None
    assert abs(single - batched) < 1e-4


def test_too_small_pool_fails_in_batch(lab) -> None:
    results = lab.build_and_score_many([["a", "b"], [f"c{i}" for i in range(45)]])
    assert results[0] == ([], None)        # < 23 embeddable cards
    assert results[1][0] and results[1][1] is not None


class _RecordingLabeler:
    """Implements both methods; records which one _label_pools calls."""

    def __init__(self) -> None:
        self.many_calls = 0

    def build_and_score(self, pool):
        return (["x"], 1.0)

    def build_and_score_many(self, pools):
        self.many_calls += 1
        return [(["x"], float(len(p))) for p in pools]


class _SingleOnlyLabeler:
    def build_and_score(self, pool):
        return (list(pool), float(len(pool)))


def test_label_pools_prefers_batch_method() -> None:
    lab = _RecordingLabeler()
    out = _label_pools(lab, [["a"], ["b", "c"]])
    assert lab.many_calls == 1
    assert out == [(["x"], 1.0), (["x"], 2.0)]


def test_label_pools_falls_back_to_per_pool() -> None:
    out = _label_pools(_SingleOnlyLabeler(), [["a"], ["b", "c"]])
    assert out == [(["a"], 1.0), (["b", "c"], 2.0)]
