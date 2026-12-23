"""The agent names a model pilots, each with the service that picks for it."""

from __future__ import annotations

from pathlib import Path

from draft.application.piloted_drafters._service import AgentPickService, PickFault, Picking
from draft.domain.agent_mix import FORGE_BUILTINS
from draft.infrastructure.agent_checkpoints import load_agent
from draft.infrastructure.draft_worker import LIVE_PACKS, PickRequest
from run_files.torch_training import select_device
from sealed.infrastructure.card_files import ConvertedCards


class AgentRegistryError(ValueError):
    """An agent name nothing drafts for, or an agent that cannot play the live draft
    (FR-011/FR-012)."""


class AgentRegistry:
    """Maps each model-piloted agent name to its :class:`AgentPickService`."""

    def __init__(self, services: dict[str, AgentPickService]) -> None:
        """Refuses an agent trained for another number of packs than a live draft has. Its
        pack size cannot be checked here: a random set's is only known once it is opened,
        and a pick past the agent's capacity is then a pick fault."""
        for label, service in services.items():
            _check_packs(label, service)
        self._services = services

    @classmethod
    def from_checkpoints(
        cls, bindings: dict[str, Path], mix_labels: set[str], cards: ConvertedCards,
        picking: Picking,
    ) -> AgentRegistry:
        """The agents of ``bindings``, name to checkpoint, all picking as ``picking`` says.
        Every name of ``mix_labels`` must be one of them or a Forge built-in."""
        _check_mix_labels(mix_labels, set(bindings))
        return cls({
            label: _load_service(label, path, cards, picking) for label, path in bindings.items()
        })

    @classmethod
    def of_services(
        cls, services: dict[str, AgentPickService], mix_labels: set[str],
    ) -> AgentRegistry:
        """Agents already loaded, each with its own way of picking. Every name of
        ``mix_labels`` must be one of them or a Forge built-in."""
        _check_mix_labels(mix_labels, set(services))
        return cls(services)

    @property
    def external_labels(self) -> frozenset[str]:
        """The names whose picks the draft worker must ask for."""
        return frozenset(self._services)

    def pick(self, request: PickRequest) -> str:
        """The card the request's agent takes; :class:`PickFault` when it has none."""
        service = self._services.get(request.agent)
        if service is None:
            raise PickFault(f"no model bound for label {request.agent!r}")
        return service.pick(request)

    def reset_draft(self, draft_id: str) -> None:
        """Forget a finished or abandoned draft."""
        for service in self._services.values():
            service.reset_draft(draft_id)


def _check_mix_labels(mix_labels: set[str], bound: set[str]) -> None:
    for label in sorted(mix_labels - bound - FORGE_BUILTINS):
        raise AgentRegistryError(
            f"agent name {label!r} is neither a Forge built-in "
            f"({', '.join(sorted(FORGE_BUILTINS))}) nor bound via "
            "--agent-checkpoint"
        )


def _load_service(
    label: str, path: Path, cards: ConvertedCards, picking: Picking,
) -> AgentPickService:
    if not path.exists():
        raise AgentRegistryError(f"checkpoint for label {label!r} not found: {path}")
    return AgentPickService(load_agent(path, select_device()), cards, picking)


def _check_packs(label: str, service: AgentPickService) -> None:
    if service.packs != LIVE_PACKS:
        raise AgentRegistryError(
            f"checkpoint {label!r} trained for {service.packs} packs, but the "
            f"live draft has {LIVE_PACKS}"
        )
