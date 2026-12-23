"""The card a model takes from a live pack, and when it has none to take."""

from __future__ import annotations

import pytest
import torch

from draft.application.piloted_drafters import AgentPickService, PickFault, Picking
from tests.unit.draft.agent_files import small_agent
from tests.unit.draft.application.piloted_drafters.live_picks import KnownCards, request

_PACK = ["A", "B", "C", "D"]


def _agent(**architecture):
    return small_agent(P=4, **architecture).eval()


def test_the_pick_is_a_card_of_the_pack():
    assert AgentPickService(_agent(), KnownCards()).pick(request(_PACK)) in _PACK


def test_a_card_without_an_embedding_is_never_picked():
    for seed in range(8):
        service = AgentPickService(small_agent(seed, P=4).eval(), KnownCards("C", seed=seed))
        assert service.pick(request(_PACK)) in {"A", "B", "D"}


def test_a_pack_without_any_embedding_is_a_fault():
    with pytest.raises(PickFault, match="un-embeddable"):
        AgentPickService(_agent(), KnownCards("X", "Y")).pick(request(["X", "Y"]))


def test_a_pick_past_the_agent_s_capacity_is_a_fault():
    with pytest.raises(PickFault, match="exceeds checkpoint capacity P=4"):
        AgentPickService(_agent(), KnownCards()).pick(request(["A", "B"], pick_number=5))


def test_an_error_inside_the_policy_is_a_fault_not_a_crash():
    model = _agent()
    model.forward = None
    with pytest.raises(PickFault, match="policy error"):
        AgentPickService(model, KnownCards()).pick(request(_PACK))


def test_a_weight_change_shows_at_the_very_next_pick():
    """The online trainer updates the model its learner drafters are piloted by (FR-012)."""
    model = _agent()
    service = AgentPickService(model, KnownCards())
    before = service.pick(request(_PACK))
    with torch.no_grad():
        for parameter in model.policy_head.parameters():
            parameter.neg_()
    assert service.pick(request(_PACK)) != before


def test_the_model_s_mode_is_the_caller_s():
    model = _agent().train()
    AgentPickService(model, KnownCards()).pick(request(_PACK))
    assert model.training


def test_services_seeded_alike_sample_the_same_picks():
    model, picking = _agent(), Picking("sample", temperature=2.0, seed=7)
    ours, theirs = (AgentPickService(model, KnownCards(), picking) for _ in range(2))
    picks = [ours.pick(request(_PACK)) for _ in range(6)]
    assert picks == [theirs.pick(request(_PACK)) for _ in range(6)]
    assert len(set(picks)) > 1


def test_a_seed_and_an_agent_fix_the_sampled_picks():
    """Three requests of one drafter: an 11-card pack, then the two it is passed."""
    service = AgentPickService(
        small_agent(P=6, n_heads=1).eval(), KnownCards(),
        Picking("sample", temperature=1.5, seed=123))
    packs = [[f"c{pack}{i}" for i in range(11 - pack)] for pack in range(3)]
    picks = [service.pick(request(pack, pick_number=i)) for i, pack in enumerate(packs, start=1)]
    assert picks == ["c01", "c10", "c28"]


def test_an_unknown_pick_mode_is_refused():
    with pytest.raises(ValueError, match="beam"):
        Picking("beam")
