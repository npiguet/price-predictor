"""Two-headed draft agent: SAB trunk + imitation policy + MC-regression critic.

Follows ``sealed/domain/deck_picker.py`` conventions exactly (SAB trunk over a
card set, optional input projection, fail-fast ``d_model % n_heads`` check) but
is a distinct sibling: it adds typed tokens, a ``CONTEXT`` token, learned
recency/context embedding tables, and a *second* head. The ``SAB`` primitive is
imported from the scorer rather than re-implemented (FR-024).

Input layout (per example, before padding): one ``CONTEXT`` token followed by
the ``POOL``/``PACK``/``PASSED``/``TAKEN`` card tokens (data-model §3). The
policy head emits one logit per ``PACK`` token (masked softmax over ``PACK``
only); the critic head emits one scalar on the ``CONTEXT`` token (FR-027,
FR-028).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from draft.domain.pick_state import NUM_TYPES, TYPE_PACK, RawPickState
from sealed.domain.deck_scorer import SAB

__all__ = [
    "CriticScale",
    "DraftAgentArchitectureError",
    "DraftAgentConfig",
    "DraftAgentModel",
    "PickBatch",
]


class DraftAgentArchitectureError(ValueError):
    """Raised when draft-agent architecture knobs are inconsistent (FR-026)."""


@dataclass
class DraftAgentConfig:
    """Architecture record for one draft-agent instance (data-model §4).

    ``embedding_dim`` is the ``.npz`` card embedding width; ``d_model`` is the
    transformer's internal width. When ``d_model`` is left unset it defaults to
    the concat width (frozen card embedding + 4-dim type one-hot + recency
    embeddings), so no input projection is inserted; an explicit non-default
    ``d_model`` inserts a single ``Linear(concat_width, d_model)`` (FR-025).
    ``packs`` and ``P`` (pack size) come from the corpus and size the
    ``pack_number`` / ``pick_number`` / ``pick_ago`` tables.
    """

    embedding_dim: int
    packs: int
    P: int
    d_model: int | None = None
    n_layers: int = 4
    n_heads: int = 8
    ff_dim: int | None = None
    dropout: float = 0.0
    d_packs_ago: int = 4
    d_pick_ago: int = 8

    def __post_init__(self) -> None:
        if self.d_model is None:
            self.d_model = self.concat_width
        if self.ff_dim is None:
            self.ff_dim = 4 * self.d_model
        self._check_widths()

    def _check_widths(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_model % self.n_heads != 0:
            raise DraftAgentArchitectureError(
                f"d_model ({self.d_model}) must be divisible by n_heads "
                f"({self.n_heads}); pick a head count that divides the model width."
            )

    @property
    def concat_width(self) -> int:
        """Width of a card token before the (optional) input projection."""
        return self.embedding_dim + NUM_TYPES + self.d_packs_ago + self.d_pick_ago


@dataclass(frozen=True)
class CriticScale:
    """The mean and standard deviation of the rewards the critic learned from: its
    head predicts a reward standardized by them."""

    mean: float
    std: float

    def standardize(self, reward):
        """A raw reward, or an array of them, on the critic's scale."""
        return (reward - self.mean) / self.std


@dataclass(frozen=True)
class PickBatch:
    """Pick states as the model reads them: ``B`` states padded with zeros to the
    longest, ``N`` tokens, on one device. The numbers of a pack and a pick are 1-based.
    """

    card_emb: torch.Tensor     # (B, N, embedding_dim) float32, the frozen card embeddings
    type_idx: torch.Tensor     # (B, N) int64, TYPE_*
    packs_ago: torch.Tensor    # (B, N) int64
    pick_ago: torch.Tensor     # (B, N) int64
    card_mask: torch.Tensor    # (B, N) bool, True = a card, False = padding
    pack_number: torch.Tensor  # (B,) int64
    pick_number: torch.Tensor  # (B,) int64

    @property
    def pack_mask(self) -> torch.Tensor:
        """``(B, N)`` bool: the cards of the current pack, the ones that can be picked."""
        return (self.type_idx == TYPE_PACK) & self.card_mask

    @classmethod
    def padded(
        cls, states: Sequence[RawPickState], table: np.ndarray | torch.Tensor,
        device: torch.device,
    ) -> PickBatch:
        """The batch of ``states`` on ``device``. ``table`` is the embedding matrix
        their ``card_idx`` are rows of: an array, or a tensor already on ``device``."""
        lengths = np.array([state.n_tokens for state in states])
        mask = np.arange(lengths.max())[None, :] < lengths[:, None]

        def tokens(field: str) -> np.ndarray:
            rows = np.zeros(mask.shape, dtype=np.int64)
            rows[mask] = np.concatenate([getattr(state, field) for state in states])
            return rows

        def placed(array: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(array).to(device)

        card_mask = placed(mask)
        rows = tokens("card_idx")
        card_emb = (
            placed(table[rows]) if isinstance(table, np.ndarray) else table[placed(rows)])
        return cls(
            card_emb=card_emb.masked_fill_(~card_mask.unsqueeze(-1), 0.0),
            type_idx=placed(tokens("type_idx")),
            packs_ago=placed(tokens("packs_ago")),
            pick_ago=placed(tokens("pick_ago")),
            card_mask=card_mask,
            pack_number=torch.tensor([state.pack_number for state in states], device=device),
            pick_number=torch.tensor([state.pick_number for state in states], device=device),
        )


class DraftAgentModel(nn.Module):
    """SAB trunk over [CONTEXT, cards…] with a policy head and a critic head."""

    def __init__(self, config: DraftAgentConfig) -> None:
        super().__init__()
        self.config = config
        d_model = config.d_model

        if config.d_model != config.concat_width:
            self.input_projection: nn.Module = nn.Linear(config.concat_width, d_model)
        else:
            self.input_projection = nn.Identity()

        # Learned recency tables. packs_ago ∈ {0,1,2}; pick_ago ∈ {0,…,P-1}.
        self.packs_ago_embed = nn.Embedding(3, config.d_packs_ago)
        self.pick_ago_embed = nn.Embedding(config.P, config.d_pick_ago)
        # CONTEXT token = pack_number embed + pick_number embed (both d_model).
        # 1-based indices, so size tables one larger and index directly.
        self.pack_number_embed = nn.Embedding(config.packs + 1, d_model)
        self.pick_number_embed = nn.Embedding(config.P + 1, d_model)

        self.sab_layers = nn.ModuleList([
            SAB(d_model, config.n_heads, config.ff_dim, dropout=config.dropout)
            for _ in range(config.n_layers)
        ])
        self.policy_head = nn.Linear(d_model, 1)
        self.critic_head = nn.Linear(d_model, 1)

    def forward(self, batch: PickBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(policy_logits (B, N), critic (B,))``.

        ``policy_logits`` is meaningful only at ``PACK`` positions
        (:attr:`PickBatch.pack_mask`); the caller masks the rest before
        softmax/CE. ``critic`` reads the ``CONTEXT`` token.
        """
        x = self.forward_features(batch)
        critic = self.critic_head(x[:, 0, :]).squeeze(-1)        # (B,)
        policy_logits = self.policy_head(x[:, 1:, :]).squeeze(-1)  # (B, N)
        return policy_logits, critic

    def forward_features(self, batch: PickBatch) -> torch.Tensor:
        """The trunk's output, ``(B, 1+N, d_model)``: the ``CONTEXT`` token at
        position 0, then the card tokens; the front half of :meth:`forward`,
        which reads its two heads off it."""
        card_tok = self._card_tokens(batch)
        context_tok = (
            self.pack_number_embed(batch.pack_number) + self.pick_number_embed(batch.pick_number)
        ).unsqueeze(1)  # (B, 1, d_model)

        x = torch.cat([context_tok, card_tok], dim=1)  # (B, 1+N, d_model)

        # key_padding_mask: True = ignore. CONTEXT (col 0) is always real.
        ctx_real = torch.zeros(x.size(0), 1, dtype=torch.bool, device=x.device)
        attn_padding_mask = torch.cat([ctx_real, ~batch.card_mask], dim=1)
        for sab in self.sab_layers:
            x = sab(x, attn_padding_mask=attn_padding_mask)
        return x

    def _card_tokens(self, batch: PickBatch) -> torch.Tensor:
        """Each card's vector, type one-hot and recency embeddings, projected
        to ``(B, N, d_model)``."""
        type_onehot = F.one_hot(batch.type_idx, NUM_TYPES).to(batch.card_emb.dtype)
        card_feat = torch.cat(
            [batch.card_emb, type_onehot, self.packs_ago_embed(batch.packs_ago),
             self.pick_ago_embed(batch.pick_ago)],
            dim=-1,
        )
        return self.input_projection(card_feat)
