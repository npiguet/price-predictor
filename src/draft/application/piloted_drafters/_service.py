"""A pick request turned into the card one agent takes (data-model §2.5).

A pick is one forward pass over one state, with a single read back from the device: the
worker waits for each answer, so there is never a second pick to batch it with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from draft.domain.agent_model import DraftAgentModel, PickBatch
from draft.domain.pick_state import (
    TYPE_PACK,
    DraftState,
    OnlineDraftStateTracker,
    RawPickState,
)
from sealed.infrastructure.card_files import ConvertedCards

if TYPE_CHECKING:  # an import cycle
    from draft.application.generate_draft_data import PickRequest


class PickFault(Exception):
    """A condition preventing a model-piloted drafter's genuine pick (data-model §3).

    Carrying it out abandons the in-flight draft; the policy never substitutes a
    Forge/first-card/random choice (SC-002).
    """


@dataclass(frozen=True, slots=True)
class Picking:
    """How a service turns the policy's ``PACK`` logits into a draft pick.

    ``argmax`` takes the top card; ``sample`` draws at ``temperature`` from a
    per-service generator seeded with ``seed`` (unseeded when None), so two
    services seeded identically reproduce their picks (SC-007).
    """

    mode: str = "argmax"
    temperature: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("argmax", "sample"):
            raise ValueError(f"unknown pick mode {self.mode!r}")


def _table_state(state: DraftState, cards: list) -> RawPickState:
    """``state`` with only ``cards``, each the row of its place in the list."""
    return RawPickState(
        card_idx=np.arange(len(cards)),
        type_idx=np.array([card.token_type for card in cards]),
        packs_ago=np.array([card.packs_ago for card in cards]),
        pick_ago=np.array([card.pick_ago for card in cards]),
        pack_number=state.pack_number,
        pick_number=state.pick_number,
        action_position=-1,  # what the policy is asked for
    )


class AgentPickService:
    """One agent serving live picks.

    The caller owns ``model``, its mode and its device: the service holds it by reference
    and never switches it, so a trainer that updates it is piloting with the new weights
    at the very next pick (spec 021 FR-012).
    """

    def __init__(
        self, model: DraftAgentModel, cards: ConvertedCards, picking: Picking = Picking(),
    ) -> None:
        self._model = model
        self._cards = cards
        self._picking = picking
        # A generator of its own, so two services seeded alike reproduce their picks
        # (SC-007); on the CPU, where the logits are read back.
        self._generator = torch.Generator()
        if picking.seed is not None:
            self._generator.manual_seed(picking.seed)
        self._trackers: dict[tuple[str, int], OnlineDraftStateTracker] = {}

    @property
    def packs(self) -> int:
        """The packs per drafter the agent was trained for."""
        return self._model.config.packs

    def reset_draft(self, draft_id: str) -> None:
        """Discard all trackers for a finished/abandoned draft."""
        for key in [k for k in self._trackers if k[0] == draft_id]:
            del self._trackers[key]

    def pick(self, request: PickRequest) -> str:
        """Return the policy's chosen card for ``request``; raise on any fault.

        Any tracker/policy error is surfaced as a :class:`PickFault` so the
        supervisor abandons the draft rather than crashing the run (data-model
        §3); a persistent deterministic fault then trips the consecutive-fault
        auto-abort (FR-016).
        """
        try:
            return self._pick(request)
        except PickFault:
            raise
        except Exception as exc:  # tracker/tensor/forward error → abandon, don't crash
            raise PickFault(f"policy error: {exc}") from exc

    def _pick(self, request: PickRequest) -> str:
        if request.pick_number > self._model.config.P:
            raise PickFault(
                f"pick_number {request.pick_number} exceeds checkpoint capacity "
                f"P={self._model.config.P}"
            )
        tracker = self._trackers.get((request.draft_id, request.seat))
        if tracker is None:
            tracker = OnlineDraftStateTracker()
            self._trackers[(request.draft_id, request.seat)] = tracker

        state = tracker.observe(
            pack_number=request.pack_number,
            pick_number=request.pick_number,
            pack=request.pack,
            pod_size=request.pod_size,
        )
        chosen = self._select(state)
        tracker.commit(chosen)
        return chosen

    def _select(self, state: DraftState) -> str:
        batch, pack_cards = self._embed(state)
        with torch.no_grad():
            policy_logits, _ = self._model(batch)
        rows = [row for row, _ in pack_cards]
        pack_logits = policy_logits[0, rows].cpu()  # single device→host sync
        return pack_cards[self._choose(pack_logits)][1]

    def _embed(self, state: DraftState) -> tuple[PickBatch, list[tuple[int, str]]]:
        """The state as the model reads it, and the ``(token, card name)`` of every
        card that can be picked. A card without an embedding is no token, as in
        training."""
        embedded = [(card, self._cards.embedding(card.name)) for card in state.cards]
        embedded = [(card, vector) for card, vector in embedded if vector is not None]
        pack_cards = [
            (i, card.name) for i, (card, _) in enumerate(embedded) if card.token_type == TYPE_PACK]
        if not pack_cards:
            raise PickFault("every legal action is un-embeddable")
        raw = _table_state(state, [card for card, _ in embedded])
        table = np.stack([vector for _, vector in embedded]).astype(np.float32)
        return PickBatch.padded([raw], table, self._device()), pack_cards

    def _device(self) -> torch.device:
        return next(self._model.parameters()).device

    def _choose(self, pack_logits) -> int:
        """The index into ``pack_logits`` the picking mode takes."""
        if self._picking.mode == "sample":
            probs = torch.softmax(pack_logits / self._picking.temperature, dim=-1)
            return int(torch.multinomial(probs, 1, generator=self._generator).item())
        return int(torch.argmax(pack_logits).item())
