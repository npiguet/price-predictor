"""Drafted pods as a drafts corpus records them."""

from __future__ import annotations

from draft.domain.draft_record import Booster, Drafter, DraftRecord


def pod(*agents: str, draft_id: str = "d1", run_id: str = "r1") -> DraftRecord:
    """A pod with one drafter per agent name, three packs of two cards each: seat 0's deck
    is ``["deck0"]``, and pack ``k`` holds ``p<k>a`` and ``p<k>b``."""
    return DraftRecord(
        draft_id=draft_id, run_id=run_id, timestamp="2026-08-10T00:00:00Z",
        drafters=[Drafter(agent, [f"deck{seat}"], 1.0) for seat, agent in enumerate(agents)],
        boosters=[Booster("BLB", [f"p{k}a", f"p{k}b"]) for k in range(3 * len(agents))],
    )
