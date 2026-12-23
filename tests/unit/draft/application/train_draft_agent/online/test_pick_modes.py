"""Per-label pick modes: a label named in ``--agent-temp`` samples, the rest argmax.

Covers spec FR-004 / FR-021 and research D5. Argmax is the *default* — the map
has to name a frozen label to sample it — because sampling a frozen agent would
not merely lower its own score: a draft allocates one fixed pool of cards, so a
card it wrongly declines flows downstream to its podmates, the learner among
them. A sampled field hands the learner cards a properly-playing agent would
have kept. Naming one anyway is a deliberate experiment, so it is supported.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from draft.application.train_draft_agent.online import TrainDraftAgentOnlineConfig
from draft.application.train_draft_agent.online._diagnostics import SweepPolicies
from draft.application.train_draft_agent.online._start import LoadedLearner, build_pick_services
from tests.unit.draft.agent_files import save_agent, small_agent

LEARNER, ANCHOR = "gen-3", "gen-1"


@pytest.fixture
def pickings(tmp_path, monkeypatch):
    """What each label's service is built with, for a ``--agent-temp`` map: its model and
    its picking, in the order they are built."""
    monkeypatch.setattr(
        "draft.application.piloted_drafters.AgentPickService",
        lambda model, _cards, picking: (model, picking))
    saved = save_agent(tmp_path, small_agent())
    live = small_agent()
    loaded = LoadedLearner(None, 8, torch.device("cpu"), SweepPolicies(live, live))

    def build(agent_temperatures):
        config = TrainDraftAgentOnlineConfig(
            learner_label=LEARNER, frozen={"gen-2": saved, ANCHOR: saved}, seed=42,
            agent_temperatures=agent_temperatures, scorer_checkpoint=Path("s.pt"),
            cards_path=Path("cards"), output_path=Path("d.jsonl"),
            checkpoint_dir=Path("run"), worker_log_dir=Path("logs"),
        )
        services = build_pick_services(config, loaded, None, agent_temperatures[LEARNER])
        assert services[LEARNER][0] is live, "the in-training instance, not a copy (FR-012)"
        assert services[ANCHOR][0] is not live
        return {label: (p.mode, p.temperature, p.seed) for label, (_, p) in services.items()}

    return build


def test_a_frozen_agent_the_map_omits_plays_argmax(pickings):
    assert pickings({LEARNER: 3.0}) == {
        ANCHOR: ("argmax", 1.0, None), "gen-2": ("argmax", 1.0, None),
        LEARNER: ("sample", 3.0, 42),
    }


def test_a_frozen_agent_the_map_names_samples_on_a_stream_of_its_own(pickings):
    assert pickings({LEARNER: 3.0, ANCHOR: 1.5, "gen-2": 0.5}) == {
        ANCHOR: ("sample", 1.5, 43), "gen-2": ("sample", 0.5, 44), LEARNER: ("sample", 3.0, 42),
    }


def test_the_frozen_agents_are_built_in_label_order_and_the_learner_last(pickings):
    """Building a model draws from the torch RNG the run is seeded with."""
    assert list(pickings({LEARNER: 3.0})) == [ANCHOR, "gen-2", LEARNER]
