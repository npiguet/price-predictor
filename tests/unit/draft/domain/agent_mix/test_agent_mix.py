"""Parsing and rendering the --agent-mix spec (FR-006)."""

from __future__ import annotations

import pytest

from draft.domain.agent_mix import AgentMixError, format_agent_mix, parse_agent_mix


def test_parse_default_spec() -> None:
    mix = parse_agent_mix("forge-full:6,forge-r30:1,forge-r100:1")
    assert mix == [("forge-full", 6), ("forge-r30", 1), ("forge-r100", 1)]


def test_format_round_trip() -> None:
    spec = "forge-full:6,forge-r30:1,forge-r100:1"
    assert format_agent_mix(parse_agent_mix(spec)) == spec


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "forge-full", "forge-full:0", "forge-full:-1",
     "forge-full:x", ":3", "forge-full:1:2"],
)
def test_malformed_specs_raise(bad: str) -> None:
    with pytest.raises(AgentMixError):
        parse_agent_mix(bad)
