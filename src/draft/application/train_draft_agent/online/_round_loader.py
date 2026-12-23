"""One round's records turned into learner examples over a per-round embedding
table (data-model §2/§3), with the learner drafters' rewards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from draft.application.train_draft_agent._examples import missing_cards_sample
from draft.application.train_draft_agent.online._examples import OnlineExample
from draft.application.train_draft_agent.online._log import _log
from draft.domain.draft_record import DraftGeometry, DraftRecord, leave_one_out_rewards
from draft.domain.pick_state import iter_seat_pick_states
from sealed.infrastructure.card_files import CardEmbeddingTable

# --------------------------------------------------------------------------- #
# Round loader (data-model §2, research D6/D14)
# --------------------------------------------------------------------------- #

@dataclass
class RoundBatch:
    """One round's fresh, single-use data. Built, consumed once, then dropped."""

    examples: list[OnlineExample] = field(default_factory=list)
    drafter_examples: list[list[OnlineExample]] = field(default_factory=list)
    learner_rewards: list[float] = field(default_factory=list)
    table: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 1), dtype=np.float32),
    )
    dropped_drafters: int = 0
    index: int = 0
    records: list[DraftRecord] = field(default_factory=list)
    gen_seconds: float = 0.0


def learner_drafter_rewards(
    record: DraftRecord, learner_label: str,
) -> tuple[list[tuple[int, float]], int]:
    """``(drafter_index, R)`` for every surviving learner drafter, plus the drop count.

    ``R`` is the pod-relative leave-one-out ``deck_score`` (FR-008). Two kinds of
    learner drafter are excluded and counted as dropped (FR-022, data-model §4):

    * a failed build (``deck_score is None``) — no score, so no reward; and
    * a drafter whose pod has **no other** scored drafter, whose leave-one-out
      baseline is undefined. ``leave_one_out_rewards`` substitutes ``0.0`` for
      the empty mean there, which would silently turn the raw ``deck_score``
      into the reward on a different scale from every other drafter's.
    """
    rewards = leave_one_out_rewards(record)
    n_scored = sum(1 for drafter in record.drafters if drafter.deck_score is not None)
    surviving: list[tuple[int, float]] = []
    dropped = 0
    for drafter_idx, drafter in enumerate(record.drafters):
        if drafter.agent != learner_label:
            continue
        reward = rewards[drafter_idx]
        if reward is None or n_scored < 2:
            dropped += 1
            continue
        surviving.append((drafter_idx, float(reward)))
    return surviving, dropped


class RoundLoader:
    """Turns one round's records into learner examples over a per-round table.

    Like gen-2's ``_Loader``, it holds each distinct card's embedding once,
    in a ``CardEmbeddingTable``, and examples keep int rows; there is no
    multi-corpus split. The table is rebuilt per round (research D14): a round
    touches only a few hundred cards, and a table that accumulated across an
    hours-long run would grow without bound and be re-``stack``ed every round.
    """

    def __init__(self, locator) -> None:
        self._table = CardEmbeddingTable(locator)

    def build(self, records: list[DraftRecord], learner_label: str) -> RoundBatch:
        """Walk every learner drafter of every record into a fresh :class:`RoundBatch`."""
        self._table.clear()

        batch = RoundBatch(records=list(records))
        for record in records:
            geo = DraftGeometry.from_record(record)
            surviving, dropped = learner_drafter_rewards(record, learner_label)
            batch.dropped_drafters += dropped
            for drafter_idx, reward in surviving:
                drafter_examples = [
                    OnlineExample(
                        card_idx=state.card_idx,
                        type_idx=state.type_idx,
                        packs_ago=state.packs_ago,
                        pick_ago=state.pick_ago,
                        pack_number=state.pack_number,
                        pick_number=state.pick_number,
                        action_token=state.action_position,
                    )
                    for state in iter_seat_pick_states(
                        geo, record.boosters, drafter_idx, self._table.row,
                    )
                    # action_position == -1 ⇒ the taken card has no .npz, so
                    # there is no usable action to reinforce at this pick.
                    if state.action_position >= 0
                ]
                batch.drafter_examples.append(drafter_examples)
                batch.learner_rewards.append(reward)
                batch.examples.extend(drafter_examples)

        missing = self._table.missing
        if missing:
            _log(
                f"Dropped {len(missing)} cards with no .npz embedding "
                f"(e.g. {missing_cards_sample(missing)})"
            )

        batch.table = self._table.matrix()
        return batch
