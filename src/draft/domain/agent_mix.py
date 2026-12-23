"""Agent names, and the ``--agent-mix`` a pod's drafters are drawn from (FR-006).

An agent mix is a comma-separated ``label:weight`` spec, e.g.
``forge-full:6,forge-r30:1,forge-r100:1``. Each drafter draws its agent
independently from this categorical, in the Java worker; this module is the
single owner of the spec's grammar.
"""

from __future__ import annotations

__all__ = ["FORGE_BUILTINS", "AgentMixError", "format_agent_mix", "parse_agent_mix"]

#: The agents Forge itself drafts as: they need no checkpoint.
FORGE_BUILTINS = frozenset({"forge-full", "forge-r30", "forge-r100"})


class AgentMixError(ValueError):
    """Raised when an ``--agent-mix`` spec is malformed."""


def parse_agent_mix(spec: str) -> list[tuple[str, int]]:
    """Parse ``label:weight,label:weight,…`` into ``[(label, weight), …]``.

    Weights must be positive integers; labels must be non-empty and free of the
    ``:`` / ``,`` separators. Order is preserved.
    """
    if not spec or not spec.strip():
        raise AgentMixError("agent mix must be a non-empty 'label:weight,...' spec")
    tokens = (token.strip() for token in spec.split(","))
    out = [_parse_entry(token) for token in tokens if token]
    if not out:
        raise AgentMixError("agent mix must contain at least one 'label:weight' entry")
    return out


def _parse_entry(token: str) -> tuple[str, int]:
    """One stripped, non-empty ``label:weight`` entry."""
    if token.count(":") != 1:
        raise AgentMixError(
            f"agent-mix entry {token!r} must be exactly 'label:weight'"
        )
    label, _, weight_str = token.partition(":")
    label = label.strip()
    if not label:
        raise AgentMixError(f"agent-mix entry {token!r} has an empty label")
    return label, _parse_weight(label, weight_str)


def _parse_weight(label: str, weight_str: str) -> int:
    try:
        weight = int(weight_str)
    except ValueError:
        raise AgentMixError(
            f"agent-mix weight for {label!r} must be an integer, got {weight_str!r}"
        ) from None
    if weight < 1:
        raise AgentMixError(
            f"agent-mix weight for {label!r} must be >= 1, got {weight}"
        )
    return weight


def format_agent_mix(mix: list[tuple[str, int]]) -> str:
    """Render the canonical ``label:weight,…`` form (for forwarding to the worker)."""
    return ",".join(f"{label}:{weight}" for label, weight in mix)
