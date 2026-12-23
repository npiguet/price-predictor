"""The checks the online trainer makes before it loads a model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from draft.application.train_draft_agent.online._config_validation import check_embedding_width


def test_the_checkpoint_s_width_is_held_against_the_stored_embeddings(tmp_path):
    (tmp_path / "cache" / "a").mkdir(parents=True)
    np.savez(tmp_path / "cache" / "a" / "c.npz", embedding=np.zeros(6, dtype=np.float32))
    config = SimpleNamespace(
        cards_path=tmp_path / "cards", card_embeddings_path=tmp_path / "cache")
    assert check_embedding_width(SimpleNamespace(embedding_dim=6), config) == 6
    with pytest.raises(ValueError, match=r"under .*cache are 6-wide"):
        check_embedding_width(SimpleNamespace(embedding_dim=8), config)
