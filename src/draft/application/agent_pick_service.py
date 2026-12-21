"""Live policy inference glue: a pick-request → a chosen card (data-model §2.5).

Wraps one loaded draft-agent checkpoint and turns each external drafter
``PickRequest`` into the card the trained policy would take: reconstruct the
typed-token state with a per-drafter :class:`OnlineDraftStateTracker`, embed it
(dropping un-embeddable cards as in training), run one policy forward, mask the
logits to the ``PACK`` positions, and pick (argmax or seeded temperature
sample). Raises :class:`PickFault` when no genuine pick is possible.

Performance (Principle VIII): the model and locator load once; ``.npz``
embeddings are memoized by the locator; tensorization builds one tiny example on
the model device and reads back a single chosen index (one host↔device sync per
pick). Strict single-pick synchrony makes batching inapplicable (plan §Perf).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from draft.domain.draft_state import TYPE_PACK
from draft.domain.online_draft_state import OnlineDraftStateTracker

if TYPE_CHECKING:  # avoid a runtime import cycle with generate_draft_data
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


@dataclass(slots=True)
class _EmbeddedState:
    """The embeddable tokens of one state, as the policy forward reads them."""

    embs: list = field(default_factory=list)
    type_ids: list[int] = field(default_factory=list)
    packs_ago: list[int] = field(default_factory=list)
    pick_ago: list[int] = field(default_factory=list)
    pack_positions: list[tuple[int, str]] = field(default_factory=list)  # (row, card name)

    def add(self, card, emb) -> None:
        import numpy as np

        if card.token_type == TYPE_PACK:
            self.pack_positions.append((len(self.embs), card.name))
        self.embs.append(np.asarray(emb, dtype=np.float32))
        self.type_ids.append(card.token_type)
        self.packs_ago.append(card.packs_ago)
        self.pick_ago.append(card.pick_ago)

    def model_inputs(self, state, dim: int, torch, device) -> tuple:
        """The forward's seven inputs for this one-example batch."""
        import numpy as np

        n = len(self.embs)
        card_emb = torch.from_numpy(np.stack(self.embs).reshape(1, n, dim)).to(device)

        def long_row(values: list[int]):
            return torch.tensor([values], dtype=torch.long, device=device)

        return (
            card_emb, long_row(self.type_ids), long_row(self.packs_ago), long_row(self.pick_ago),
            torch.ones((1, n), dtype=torch.bool, device=device),
            torch.tensor([state.pack_number], dtype=torch.long, device=device),
            torch.tensor([state.pick_number], dtype=torch.long, device=device),
        )


class AgentPickService:
    """One loaded checkpoint serving live picks for its agent name."""

    def __init__(
        self,
        checkpoint_path: Path,
        locator,
        *,
        device=None,
        picking: Picking = Picking(),
    ) -> None:
        import torch

        from draft.infrastructure.draft_agent_store import DraftAgentStore

        # This constructor owns the model it loads, so it also owns its mode
        # and placement (``from_model`` deliberately does not).
        device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model = DraftAgentStore().load_model(checkpoint_path, device)
        self._init(model, locator, device=device, picking=picking)

    @classmethod
    def from_model(
        cls,
        model,
        locator,
        *,
        device,
        picking: Picking = Picking(),
    ) -> "AgentPickService":
        """Wrap an **already-constructed** model instead of loading a checkpoint.

        The service holds the model by reference, so a weight update is visible
        to the very next pick with no copy and no explicit push — which is how
        the online trainer's learner drafters are guaranteed to be piloted by the
        current in-training policy (spec 021 FR-012).

        The **caller owns the model**: this does not call ``.eval()``,
        ``.train()``, or ``.to(device)``. The online trainer switches the model
        to ``eval()`` for generation and ``train()`` for the update, and would
        be fighting the service if the service touched mode too.
        """
        service = cls.__new__(cls)
        service._init(model, locator, device=device, picking=picking)
        return service

    def _init(self, model, locator, *, device, picking: Picking) -> None:
        import torch

        self._torch = torch
        self._model = model
        self._config = model.config
        self._device = device
        self._locator = locator
        self._picking = picking
        # Per-service RNG so two services seeded identically reproduce picks
        # (SC-007); a CPU generator keeps the single per-pick sync on the readout.
        self._generator = torch.Generator()
        if picking.seed is not None:
            self._generator.manual_seed(picking.seed)
        self._trackers: dict[tuple[str, int], OnlineDraftStateTracker] = {}

    @property
    def config(self):
        return self._config

    @property
    def picking(self) -> Picking:
        return self._picking

    def reset_draft(self, draft_id: str) -> None:
        """Discard all trackers for a finished/abandoned draft."""
        for key in [k for k in self._trackers if k[0] == draft_id]:
            del self._trackers[key]

    def pick(self, request: "PickRequest") -> str:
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

    def _pick(self, request: "PickRequest") -> str:
        if request.pick_number > self._config.P:
            raise PickFault(
                f"pick_number {request.pick_number} exceeds checkpoint capacity "
                f"P={self._config.P}"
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

    def _embed(self, state) -> _EmbeddedState:
        embedded = _EmbeddedState()
        for card in state.cards:
            emb = self._locator.load_embedding(card.name)
            if emb is not None:  # dropping individual un-embeddable cards is normal
                embedded.add(card, emb)
        if not embedded.pack_positions:
            raise PickFault("every legal action is un-embeddable")
        return embedded

    def _select(self, state) -> str:
        torch = self._torch
        embedded = self._embed(state)
        inputs = embedded.model_inputs(state, self._config.embedding_dim, torch, self._device)
        with torch.no_grad():
            policy_logits, _ = self._model(*inputs)
        rows = [row for row, _ in embedded.pack_positions]
        pack_logits = policy_logits[0, rows].cpu()  # single device→host sync
        return embedded.pack_positions[self._choose(pack_logits)][1]

    def _choose(self, pack_logits) -> int:
        """The index into ``pack_logits`` the picking mode takes."""
        torch = self._torch
        if self._picking.mode == "sample":
            probs = torch.softmax(pack_logits / self._picking.temperature, dim=-1)
            return int(torch.multinomial(probs, 1, generator=self._generator).item())
        return int(torch.argmax(pack_logits).item())
