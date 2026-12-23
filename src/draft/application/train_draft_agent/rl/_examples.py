"""Gen-2 RL training states: one ``(draft, seat, pack, pick)`` example per pick,
the corpus loader that builds them and the learner drafters' trajectories over a
shared embedding table (FR-013, FR-015).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from draft.application.train_draft_agent._examples import missing_cards_sample
from draft.application.train_draft_agent.rl._log import _log
from draft.domain.draft_record import DraftGeometry, DraftRecord, leave_one_out_rewards
from draft.domain.pick_state import RawPickState, iter_seat_pick_states
from sealed.infrastructure.card_files import CardEmbeddingTable, ConvertedCards


@dataclass(slots=True)
class RLExample:
    """One ``(draft, seat, pack, pick)`` RL training state (data-model §3)."""

    state: RawPickState       # the action is its action_position, or -1
    draft_index: int
    learner_active: bool      # feeds policy-grad + entropy + KL
    critic_active: bool       # feeds critic MSE
    reward: float             # raw (pre-standardization) terminal pod-relative R
    advantage: float = 0.0    # cached detached GAE A_t (refreshed per epoch)
    value: float = 0.0        # cached critic V(s_t) (refreshed per epoch)

    @property
    def n_tokens(self) -> int:
        return self.state.n_tokens


@dataclass(frozen=True)
class _DrafterLabels:
    """One scored drafter of one draft: the draft's index and its drafter's, whether the
    drafter is a learner (its picks feed the policy gradient) and its pod-relative
    reward."""

    draft_index: int
    seat: int
    learner: bool
    reward: float


class _Loader:
    """Builds ``RLExample``s + per-learner-drafter trajectories from corpora.

    Like gen-1's ``_Loader``, it holds each distinct card's embedding
    once, in a ``CardEmbeddingTable``, and examples keep int rows. The on-policy
    corpus contributes both learner-drafter trajectories (policy gradient + critic)
    and non-learner critic coverage; ``critic_corpus`` corpora contribute critic
    coverage only — never learner trajectories (FR-013).
    """

    def __init__(self, locator: ConvertedCards, learner_agents: set[str]) -> None:
        self._learner = learner_agents
        self.max_packs = 0
        self.max_pack_size = 0
        self._table = CardEmbeddingTable(locator)

    @property
    def embedding_dim(self) -> int | None:
        """The width of the corpora's card embeddings; None when no card of
        them has one."""
        return self._table.width

    def table(self) -> np.ndarray:
        return self._table.matrix()

    def build(
        self, on_policy: list[DraftRecord], critic_only: list[DraftRecord],
    ) -> tuple[list[RLExample], list[list[RLExample]]]:
        examples: list[RLExample] = []
        trajectories: list[list[RLExample]] = []
        self._ingest(on_policy, examples, trajectories, allow_learner=True)
        self._ingest(critic_only, examples, trajectories, allow_learner=False)
        missing = self._table.missing
        if missing:
            _log(
                f"Dropped {len(missing)} distinct cards with no .npz "
                f"embedding (e.g. {missing_cards_sample(missing)})"
            )
        return examples, trajectories

    def _ingest(
        self,
        records: list[DraftRecord],
        examples: list[RLExample],
        trajectories: list[list[RLExample]],
        *,
        allow_learner: bool,
    ) -> None:
        for ri, record in enumerate(records):
            for drafter_examples, traj in self._record_drafters(ri, record, allow_learner):
                examples.extend(drafter_examples)
                if traj:
                    trajectories.append(traj)

    def _record_drafters(
        self, draft_index: int, record: DraftRecord, allow_learner: bool,
    ) -> Iterator[tuple[list[RLExample], list[RLExample]]]:
        """Each scored drafter's examples, with its trajectory (the same examples for
        a learner drafter, none for any other)."""
        geo = DraftGeometry.from_record(record)
        self.max_packs = max(self.max_packs, geo.packs)
        self.max_pack_size = max(self.max_pack_size, geo.pack_size)
        rewards = leave_one_out_rewards(record)
        for drafter_idx, drafter in enumerate(record.drafters):
            reward = rewards[drafter_idx]
            if reward is None:
                continue  # failed build → excluded entirely (FR-015)
            is_learner = allow_learner and drafter.agent in self._learner
            labels = _DrafterLabels(draft_index, drafter_idx, is_learner, float(reward))
            drafter_examples = self._drafter_examples(record, geo, labels)
            yield drafter_examples, (list(drafter_examples) if is_learner else [])

    def _drafter_examples(
        self, record: DraftRecord, geo: DraftGeometry, labels: _DrafterLabels,
    ) -> list[RLExample]:
        return [
            _example(state, labels)
            for state in iter_seat_pick_states(
                geo, record.boosters, labels.seat, self._table.row,
            )
        ]


def _example(state: RawPickState, labels: _DrafterLabels) -> RLExample:
    return RLExample(
        state=state,
        draft_index=labels.draft_index,
        learner_active=labels.learner and state.action_position >= 0,
        critic_active=True,
        reward=labels.reward,
    )
