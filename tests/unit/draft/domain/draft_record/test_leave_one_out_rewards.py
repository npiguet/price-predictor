"""Each drafter's reward relative to the rest of its pod (FR-032)."""

from __future__ import annotations

from draft.domain.draft_record import Drafter, DraftRecord, leave_one_out_rewards


def _record(*deck_scores: float | None) -> DraftRecord:
    drafters = [Drafter("forge-full", [], score) for score in deck_scores]
    return DraftRecord("d", "r", "t", drafters, boosters=[])


def test_leave_one_out_excludes_failed_drafters() -> None:
    rewards = leave_one_out_rewards(_record(10.0, 6.0, None, 2.0))
    assert rewards[0] == 10.0 - (6.0 + 2.0) / 2  # 6.0
    assert rewards[1] == 6.0 - (10.0 + 2.0) / 2  # 0.0
    assert rewards[2] is None                    # failed build, no critic
    assert rewards[3] == 2.0 - (10.0 + 6.0) / 2  # -6.0
