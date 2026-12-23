"""Which agent names are models: labels, bindings and geometry are checked before a worker
starts."""

from __future__ import annotations

import pytest

from draft.application.piloted_drafters import (
    AgentPickService,
    AgentRegistry,
    AgentRegistryError,
    PickFault,
    Picking,
)
from tests.unit.draft.agent_files import save_agent, small_agent
from tests.unit.draft.application.piloted_drafters.live_picks import KnownCards, request


def _of_checkpoints(bindings, mix_labels) -> AgentRegistry:
    return AgentRegistry.from_checkpoints(bindings, mix_labels, KnownCards(), Picking())


def _service(**architecture) -> AgentPickService:
    return AgentPickService(small_agent(**architecture).eval(), KnownCards())


@pytest.fixture
def saved(tmp_path):
    return save_agent(tmp_path, small_agent())


def test_a_mix_label_that_nothing_drafts_for_is_refused(saved):
    with pytest.raises(AgentRegistryError, match="'rival' is neither a Forge built-in"):
        _of_checkpoints({"a": saved}, {"forge-full", "a", "rival"})
    with pytest.raises(AgentRegistryError, match="'rival'"):
        AgentRegistry.of_services({"gen-3": _service()}, {"gen-3", "rival"})


def test_the_bound_labels_are_the_ones_the_worker_asks_for(saved):
    assert _of_checkpoints(
        {"a": saved}, {"forge-full", "forge-r30", "a"}).external_labels == {"a"}
    assert AgentRegistry.of_services(
        {"gen-3": _service()}, {"gen-3", "forge-r30"}).external_labels == {"gen-3"}


def test_an_agent_of_another_pack_count_is_refused(tmp_path):
    two_packs = save_agent(tmp_path, small_agent(packs=2))
    with pytest.raises(AgentRegistryError, match="trained for 2 packs"):
        _of_checkpoints({"a": two_packs}, {"a"})
    with pytest.raises(AgentRegistryError, match="trained for 2 packs"):
        AgentRegistry.of_services({"gen-3": _service(packs=2)}, {"gen-3"})


def test_a_missing_checkpoint_is_refused_by_label(tmp_path):
    with pytest.raises(AgentRegistryError, match="label 'a' not found"):
        _of_checkpoints({"a": tmp_path / "nope.pt"}, {"a"})


def test_each_label_is_picked_for_by_its_own_agent():
    pack = ["A", "B", "C", "D", "E", "F"]
    services = {str(seed): AgentPickService(small_agent(seed).eval(), KnownCards())
                for seed in range(6)}
    registry = AgentRegistry.of_services(services, set())
    alone = {label: AgentPickService(small_agent(int(label)).eval(), KnownCards()).pick(
        request(pack)) for label in services}
    assert len(set(alone.values())) > 1, "the agents disagree, so a mix-up would show"
    assert {label: registry.pick(request(pack, agent=label)) for label in services} == alone


def test_a_request_for_an_unbound_label_is_a_fault():
    with pytest.raises(PickFault, match="'x'"):
        AgentRegistry.of_services({}, set()).pick(request(["A"], agent="x"))
