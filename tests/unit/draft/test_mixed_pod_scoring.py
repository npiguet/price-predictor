"""Mixed-pod scoring is on one scale from shared boosters (US2, SC-006).

gen-1 labeling scores *every* drafter regardless of who piloted it, so a mixed pod
(agent + Forge drafters) yields a per-draft agent-minus-Forge ``deck_score`` delta
with no cross-pod normalization. This story adds no production code — it is
verified, reusing the gen-1 record-assembly path.
"""

from __future__ import annotations

from draft.application.generate_draft_data import assemble_record


class _PoolSizeLabeler:
    """Scores every drafter on one scale (a function of its drafted pool)."""

    def build_and_score(self, pool):
        return ["Plains"] * 40, float(len(pool))


def _mixed_pod_transcript() -> dict:
    # pod_size=4, packs=1, P=2 → 4 boosters; agent + Forge drafters share them.
    return {
        "draft_id": "d1",
        "boosters": [
            {"set_code": "BLB", "picks": ["A", "B"]},
            {"set_code": "BLB", "picks": ["C", "D"]},
            {"set_code": "BLB", "picks": ["E", "F"]},
            {"set_code": "BLB", "picks": ["G", "H"]},
        ],
        "drafters": [
            {"agent": "draft-agent"},
            {"agent": "forge-full"},
            {"agent": "draft-agent"},
            {"agent": "forge-full"},
        ],
    }


def test_every_drafter_scored_on_same_scale_from_shared_boosters() -> None:
    record = assemble_record(
        _mixed_pod_transcript(), run_id="r", labeler=_PoolSizeLabeler(),
    )
    # Both agent and Forge drafters carry a deck + numeric deck_score.
    assert {s.agent for s in record.drafters} == {"draft-agent", "forge-full"}
    for drafter in record.drafters:
        assert len(drafter.deck) == 40
        assert drafter.deck_score is not None

    # A per-draft agent-minus-Forge delta is well-defined (same boosters).
    agent = [s.deck_score for s in record.drafters if s.agent == "draft-agent"]
    forge = [s.deck_score for s in record.drafters if s.agent == "forge-full"]
    delta = sum(agent) / len(agent) - sum(forge) / len(forge)
    assert isinstance(delta, float)
