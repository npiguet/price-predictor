"""Gen-3 round loader: learner-only picks, per-round table, drop accounting.

Covers data-model §2/§3 and spec FR-007/FR-022.
"""

from __future__ import annotations

import numpy as np

from draft.application.train_draft_agent.online._round_loader import RoundLoader
from draft.domain.draft_record import Booster, Drafter, DraftRecord
from draft.domain.pick_state import TYPE_PACK

_POD = 4
_PACK_SIZE = 2
_DIM = 8


class _FakeLocator:
    """Deterministic vector per known name; ``None`` for names holding 'missing'."""

    def __init__(self, dim: int = _DIM) -> None:
        self._dim = dim
        self.loads: list[str] = []

    def embedding(self, name: str):
        self.loads.append(name)
        if "missing" in name:
            return None
        rng = np.random.default_rng(abs(hash(name)) % (2**32))
        return rng.standard_normal(self._dim).astype(np.float32)


def _boosters(tag: str = "a") -> list[Booster]:
    # pod_size=4, packs=1 (4 boosters), pack_size=2.
    return [
        Booster("TST", [f"{tag}k{k}c{j}" for j in range(_PACK_SIZE)])
        for k in range(_POD)
    ]


def _record(drafters: list[Drafter], tag: str = "a", draft_id: str = "d") -> DraftRecord:
    return DraftRecord(draft_id, "r", "t", drafters, _boosters(tag))


def _default_drafters() -> list[Drafter]:
    return [
        Drafter("gen-3", ["x"] * 40, 10.0),
        Drafter("gen-1", ["x"] * 40, 6.0),
        Drafter("gen-3", ["x"] * 40, 2.0),
        Drafter("forge-r30", ["x"] * 40, 4.0),
    ]


def test_only_learner_drafters_yield_examples() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(_default_drafters())], "gen-3")

    # Two learner drafters × pack_size picks each.
    assert len(batch.drafter_examples) == 2
    assert len(batch.examples) == 2 * _PACK_SIZE
    assert len(batch.learner_rewards) == 2
    assert batch.dropped_drafters == 0


def test_a_learner_drafter_with_a_failed_build_yields_no_examples() -> None:
    drafters = _default_drafters()
    drafters[2] = Drafter("gen-3", [], None)
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(drafters)], "gen-3")

    assert len(batch.drafter_examples) == 1
    assert len(batch.learner_rewards) == 1
    assert batch.dropped_drafters == 1


def test_no_learner_label_in_the_pod_yields_an_empty_round() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(_default_drafters())], "gen-9")

    assert batch.examples == []
    assert batch.learner_rewards == []
    assert batch.dropped_drafters == 0


def test_a_pick_whose_taken_card_is_unembeddable_is_dropped() -> None:
    """``action_position == -1`` means no usable action, so the pick is dropped."""
    drafters = _default_drafters()
    boosters = [
        # Seat 0 opens booster 0; its first (taken) card is un-embeddable at
        # pick 1, so that state carries no action and must not be trained on.
        Booster("TST", ["missing-1", "a0c1"]),
        Booster("TST", ["a1c0", "a1c1"]),
        Booster("TST", ["a2c0", "a2c1"]),
        Booster("TST", ["a3c0", "a3c1"]),
    ]
    record = DraftRecord("d", "r", "t", drafters, boosters)

    loader = RoundLoader(_FakeLocator())
    batch = loader.build([record], "gen-3")

    assert all(ex.state.action_position >= 0 for ex in batch.examples)
    # Seat 0 lost exactly its first pick; seat 2 kept both.
    assert len(batch.examples) == (_PACK_SIZE - 1) + _PACK_SIZE


def test_every_example_action_token_points_at_a_pack_position() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(_default_drafters())], "gen-3")

    for ex in batch.examples:
        assert 0 <= ex.state.action_position < ex.n_tokens
        assert ex.state.type_idx[ex.state.action_position] == TYPE_PACK


# Cards one learner drafter actually sees: both cards of its own booster at pick 1,
# then the single card left in the booster that wheels to it at pick 2. The card
# another drafter took from that booster is never visible to this drafter, so it is
# never loaded — the table holds sightings, not the whole pod's cards.
_CARDS_SEEN_PER_DRAFTER = _PACK_SIZE + 1
_LEARNER_DRAFTERS = 2


def test_table_covers_only_this_rounds_cards() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(_default_drafters(), tag="a")], "gen-3")

    # The two learner drafters open disjoint boosters, so their sightings are disjoint.
    assert batch.table.shape == (_LEARNER_DRAFTERS * _CARDS_SEEN_PER_DRAFTER, _DIM)
    assert batch.table.shape[0] < _POD * _PACK_SIZE  # strictly less than every card
    assert batch.table.dtype == np.float32
    max_row = max(int(ex.state.card_idx.max()) for ex in batch.examples)
    assert max_row < batch.table.shape[0]


def test_each_round_builds_a_fresh_table_not_a_growing_one() -> None:
    """A per-round table keeps an hours-long run from growing without bound."""
    loader = RoundLoader(_FakeLocator())
    first = loader.build([_record(_default_drafters(), tag="a")], "gen-3")
    second = loader.build([_record(_default_drafters(), tag="b", draft_id="e")], "gen-3")

    assert second.table.shape == first.table.shape


def test_all_of_a_drafters_picks_share_one_advantage_slot() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build([_record(_default_drafters())], "gen-3")

    for drafter_examples in batch.drafter_examples:
        assert len({ex.advantage for ex in drafter_examples}) == 1


def test_multiple_records_accumulate_into_one_round() -> None:
    loader = RoundLoader(_FakeLocator())
    batch = loader.build(
        [
            _record(_default_drafters(), tag="a", draft_id="d1"),
            _record(_default_drafters(), tag="b", draft_id="d2"),
        ],
        "gen-3",
    )

    assert len(batch.drafter_examples) == 4
    assert len(batch.learner_rewards) == 4
    # Both records' sightings land in the one round table (distinct card names).
    assert batch.table.shape[0] == 2 * _LEARNER_DRAFTERS * _CARDS_SEEN_PER_DRAFTER


def test_card_embeddings_are_loaded_once_per_distinct_card() -> None:
    """The locator memoizes; the loader must not re-request a known row."""
    locator = _FakeLocator()
    loader = RoundLoader(locator)
    loader.build([_record(_default_drafters())], "gen-3")

    distinct = set(locator.loads)
    assert len(locator.loads) == len(distinct)
