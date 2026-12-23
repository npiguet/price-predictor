"""RL loader: trajectories, learner/critic activation, failed builds, multi-corpus."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from draft.application.train_draft_agent.rl._examples import _Loader
from draft.domain.draft_record import Booster, Drafter, DraftRecord


class _FakeLocator:
    """Deterministic per-name vector; every card present (no drops)."""

    def __init__(self, dim: int = 6) -> None:
        self._dim = dim
        self._tbl: dict[str, np.ndarray] = {}

    def embedding(self, name: str) -> np.ndarray:
        if name not in self._tbl:
            self._tbl[name] = np.random.default_rng(
                abs(hash(name)) % 2**32,
            ).standard_normal(self._dim).astype(np.float32)
        return self._tbl[name]


@dataclass(frozen=True)
class _PodShape:
    """Drafters per pod, packs per drafter, and cards per pack of a test draft."""

    pod_size: int
    packs: int
    P: int


def _record(
    agents: list[str], scores: list[float | None], shape: _PodShape,
) -> DraftRecord:
    drafters = [Drafter(agents[s], [], scores[s]) for s in range(shape.pod_size)]
    boosters = [
        Booster("TST", [f"k{k}_{j}" for j in range(shape.P)])
        for k in range(shape.pod_size * shape.packs)
    ]
    return DraftRecord("d", "r", "t", drafters, boosters)


def test_learner_trajectory_and_activation() -> None:
    # pod 2, 1 pack of 4: seat0 is the learner, seat1 is Forge coverage.
    rec = _record(["gen-k", "forge-full"], [2.0, 1.0], _PodShape(pod_size=2, packs=1, P=4))
    loader = _Loader(_FakeLocator(), {"gen-k"})
    examples, trajectories = loader.build([rec], [])

    assert len(examples) == 8                 # 2 drafters × 4 picks, both have rewards
    assert len(trajectories) == 1             # only the learner drafter
    assert len(trajectories[0]) == 4          # one per pick
    # Trajectory is ordered by (pack, pick).
    assert [e.state.pick_number for e in trajectories[0]] == [1, 2, 3, 4]

    learner = [e for e in examples if e.learner_active]
    assert len(learner) == 4                  # only seat0's picks feed policy grad
    assert all(e.critic_active for e in examples)  # both drafters feed the critic
    # Leave-one-out reward: seat0 = 2.0 − 1.0 = 1.0.
    assert trajectories[0][0].reward == 1.0


def test_failed_build_drafter_is_excluded() -> None:
    # seat1 has a failed build (deck_score None) → excluded entirely (FR-015).
    rec = _record(["gen-k", "forge-full"], [2.0, None], _PodShape(pod_size=2, packs=1, P=4))
    loader = _Loader(_FakeLocator(), {"gen-k"})
    examples, trajectories = loader.build([rec], [])
    assert len(examples) == 4                  # only seat0
    assert len(trajectories) == 1
    # Pod mean has no other non-failed drafter → seat0 reward = 2.0 − 0.0.
    assert trajectories[0][0].reward == 2.0


def test_critic_corpus_never_creates_learner_trajectories() -> None:
    on_policy = _record(["gen-k", "forge-full"], [2.0, 1.0], _PodShape(pod_size=2, packs=1, P=4))
    # A second corpus, even with a gen-k drafter, contributes critic coverage only.
    critic = _record(["gen-k", "forge-full"], [3.0, 0.0], _PodShape(pod_size=2, packs=1, P=4))
    loader = _Loader(_FakeLocator(), {"gen-k"})
    examples, trajectories = loader.build([on_policy], [critic])

    assert len(trajectories) == 1              # only the on-policy learner drafter
    # Critic-corpus examples exist but none are learner_active.
    assert len(examples) == 16                 # (2+2 drafters) × 4 picks
    assert sum(e.learner_active for e in examples) == 4  # only on-policy seat0
