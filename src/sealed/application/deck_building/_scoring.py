"""The deck scores of finished decks, over their picked cards."""

from __future__ import annotations

import numpy as np
import torch

from sealed.domain.deck import BASIC_LAND_NAMES
from sealed.domain.deck_scorer import DeckScorer
from sealed.infrastructure.card_files import ConvertedCards


def score_decks(
    scorer: DeckScorer, decks: list[list[str]], cards: ConvertedCards,
) -> list[float]:
    """Score each deck's picked cards using the scorer in one batched forward pass."""
    scorer.eval()
    if not decks:
        return []

    device = next(scorer.parameters()).device
    deck_embeddings = [_load_picked_embeddings(deck, cards) for deck in decks]
    lengths = [len(e) for e in deck_embeddings]
    if max(lengths, default=0) == 0:
        return [0.0] * len(decks)

    d_model = scorer.d_model
    deck_tensors = [
        torch.from_numpy(np.stack(embeds)) if embeds else torch.zeros(0, d_model)
        for embeds in deck_embeddings
    ]
    cards_t = torch.nn.utils.rnn.pad_sequence(
        deck_tensors, batch_first=True,
    ).to(device)
    lengths_t = torch.tensor(lengths, device=device)
    mask_t = torch.arange(cards_t.size(1), device=device)[None, :] < lengths_t[:, None]

    with torch.no_grad():
        out = scorer(cards_t, mask_t).squeeze(-1)
    return out.cpu().tolist()


def _load_picked_embeddings(deck: list[str], cards: ConvertedCards) -> list[np.ndarray]:
    embeds: list[np.ndarray] = []
    for name in deck:
        if name.lower() in BASIC_LAND_NAMES:
            continue
        emb = cards.embedding(name)
        if emb is not None:
            embeds.append(emb)
    return embeds
