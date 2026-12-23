"""Live pick requests and the cards they name, without a worker."""

from __future__ import annotations

import numpy as np

from draft.application.generate_draft_data import PickRequest


class KnownCards:
    """Converted cards of width 8: a fixed random embedding for every name but ``missing``'s."""

    def __init__(self, *missing: str, seed: int = 7) -> None:
        self._missing = missing
        self._rng = np.random.default_rng(seed)
        self._embeddings: dict[str, np.ndarray] = {}

    def embedding(self, name: str) -> np.ndarray | None:
        if name in self._missing:
            return None
        if name not in self._embeddings:
            self._embeddings[name] = self._rng.standard_normal(8).astype(np.float32)
        return self._embeddings[name].copy()


def request(pack: list[str], *, agent: str = "draft-agent", pick_number: int = 1) -> PickRequest:
    """Seat 0's request in the first pack of draft ``d1``."""
    return PickRequest(
        draft_id="d1", seat=0, agent=agent, pod_size=8,
        pack_number=1, pick_number=pick_number, set_code="TST", pack=pack,
    )
