"""Deck search: build a deck of 23 nonland cards and N lands from a sealed pool.

The search holds the invariant "exactly 23 nonland cards in the deck" but
lets the land count vary from 0 up to the basic-land budget. Each iteration
considers four operations in a single batched scoring pass:

- swap a deck nonland card for a pool nonland card (deck size unchanged);
- swap a deck land for a pool land (deck size unchanged);
- add a pool land to the deck (deck size grows by one, basics shrink by one);
- remove a deck land (deck size shrinks by one, basics grow by one).

This shape lets the scorer make joint decisions like "splash a third color
because the pool has fixers" — adding a dual land and changing a nonland card to a
splash nonland card happen in separate iterations, but the search walks toward
configurations where both are present whenever the score rewards them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from sealed.domain.card_embedding_layout import card_colors, is_land_embedding
from sealed.domain.deck_scorer import DeckScorer
from sealed.domain.deck_search._moves import (
    NONLAND_DECK_SIZE,
    CandidateBatch,
    WorkingDeck,
)

# When the SA temperature has cooled below this, softmax sampling collapses to
# argmax for any realistic score scale, so we apply the greedy stop condition
# instead of grinding through iterations that no longer change the deck.
_EFFECTIVELY_GREEDY_TEMPERATURE = 1e-3

# Sentinel value for the ``restarts`` parameter selecting color-pair
# restarts: one restart per MTG two-color pair, each restart's starting 23 nonland cards
# filtered to cards whose colors are a subset of the pair. The full pool
# remains available as ``nonlands_remaining``/``lands_remaining``, so the
# search is unconstrained after the start.
COLOR_PAIRS_STRATEGY = "color-pairs"

COLOR_PAIRS: tuple[frozenset[str], ...] = (
    frozenset({"W", "U"}), frozenset({"W", "B"}),
    frozenset({"W", "R"}), frozenset({"W", "G"}),
    frozenset({"U", "B"}), frozenset({"U", "R"}),
    frozenset({"U", "G"}), frozenset({"B", "R"}),
    frozenset({"B", "G"}), frozenset({"R", "G"}),
)


@dataclass(frozen=True)
class DeckSearchSettings:
    """How a deck search runs.

    ``temperature`` 0 is greedy hill-climbing; above 0 it is simulated
    annealing, the temperature multiplied by ``cooling`` each iteration.
    ``restarts`` is a restart count (below 1 means 1) or
    ``COLOR_PAIRS_STRATEGY``.
    """

    temperature: float = 0.0
    cooling: float = 0.95
    max_iterations: int = 200
    restarts: int | str = 1


@dataclass
class _RestartState(WorkingDeck):
    """Mutable per-restart state for lockstep batched search.

    All restarts share one ``_score_batch`` call per iteration. Each restart
    tracks its own working deck, scoring history, and ``finished`` flag (set
    when the SA loop has converged at effectively-greedy temperature or when
    no legal moves remain).
    """
    current_score: float = 0.0
    best_score: float = float("-inf")
    best_nonlands: list[int] = field(default_factory=list)
    best_lands: list[int] = field(default_factory=list)
    finished: bool = False

    def start_at(self, score: float) -> None:
        self.current_score = score
        self._record_best(score)

    def take(self, slice_scores: torch.Tensor, batch: CandidateBatch, T: float) -> None:
        """Choose a move from this restart's scores and make it, or finish
        when the temperature is effectively greedy and no move improves."""
        chosen_idx, candidate_score = _select_swap(slice_scores, T)
        if T < _EFFECTIVELY_GREEDY_TEMPERATURE and candidate_score <= self.current_score:
            self.finished = True
            return
        self.apply(batch.moves[chosen_idx])
        self.current_score = candidate_score
        if candidate_score > self.best_score:
            self._record_best(candidate_score)

    def _record_best(self, score: float) -> None:
        self.best_score = score
        self.best_nonlands = list(self.deck_nonlands)
        self.best_lands = list(self.deck_lands)


class DeckSearch:
    """Build the best deck (23 nonland cards and N lands) from a pool via single-card moves.

    Starts from a random subset of 23 nonland cards and no lands, then iteratively scores
    every legal one-step move (nonland-nonland swap, land-land swap, land
    addition, land removal) in batched forward passes and applies the best.

    With ``temperature == 0`` (default), this is pure greedy hill-climbing:
    apply the best move if it improves the score, stop when no move improves.

    With ``temperature > 0``, this is simulated annealing using softmax-
    temperature sampling. SA can escape local optima — useful here because
    "splash a color + add a dual" requires two coordinated moves and the
    cold greedy can't make them both at once. The best deck seen across all
    iterations is returned (not the final one), so SA is at least as good
    as greedy in expectation.
    """

    def __init__(
        self,
        model: DeckScorer,
        pool_embeddings: dict[str, np.ndarray],
        settings: DeckSearchSettings = DeckSearchSettings(),
    ) -> None:
        self._model = model
        self._pool_embeddings = pool_embeddings
        self._temperature = settings.temperature
        self._cooling = settings.cooling
        self._max_iterations = settings.max_iterations
        self._restarts = self._validate_restarts(settings.restarts)

    @staticmethod
    def _validate_restarts(restarts: int | str) -> int | str:
        if isinstance(restarts, str):
            if restarts != COLOR_PAIRS_STRATEGY:
                raise ValueError(
                    f"restarts string must be {COLOR_PAIRS_STRATEGY!r}, "
                    f"got {restarts!r}"
                )
            return restarts
        return max(1, restarts)

    def build(self, pool_names: list[str]) -> list[str]:
        if len(pool_names) < NONLAND_DECK_SIZE:
            return list(pool_names)

        device = next(self._model.parameters()).device
        pool_arr = torch.from_numpy(
            np.stack([self._pool_embeddings[c] for c in pool_names])
        ).to(device)
        # Normalize once for the whole build; every per-iteration scoring call
        # then uses forward_prenormalized and skips a (B, L, d_model) clone.
        pool_arr = self._model.normalize_features(pool_arr)

        nonland_pool, land_pool = self._partition_pool(pool_names)
        if len(nonland_pool) < NONLAND_DECK_SIZE:
            # Not enough nonland cards to satisfy the invariant; fall back to the
            # whole pool, scorer-be-damned. This is a degenerate case in
            # practice (sealed pools of ~80+ cards always have enough nonland cards).
            return list(pool_names)

        states = self._init_restart_states(pool_names, nonland_pool, land_pool)
        self._run_search(pool_arr, states)

        best = max(states, key=lambda s: s.best_score)
        return [pool_names[i] for i in best.best_nonlands + best.best_lands]

    def _init_restart_states(
        self,
        pool_names: list[str],
        nonland_pool: list[int],
        land_pool: list[int],
    ) -> list[_RestartState]:
        """Initialize one ``_RestartState`` per restart.

        Two strategies, dispatched on ``self._restarts``:

        - integer ``N`` → ``N`` random-shuffle inits (legacy behavior).
        - ``COLOR_PAIRS_STRATEGY`` → one init per MTG two-color pair,
          each restart's initial 23 nonland cards filtered to on-color cards.
          The full pool remains as ``nonlands_remaining``/``lands_remaining``,
          so the search is unconstrained after the start.
        """
        if self._restarts == COLOR_PAIRS_STRATEGY:
            return self._color_pair_states(pool_names, nonland_pool, land_pool)
        assert isinstance(self._restarts, int)
        return self._random_restart_states(nonland_pool, land_pool, self._restarts)

    @staticmethod
    def _random_restart_states(
        nonland_pool: list[int], land_pool: list[int], count: int,
    ) -> list[_RestartState]:
        states: list[_RestartState] = []
        for _ in range(count):
            shuffled = list(nonland_pool)
            random.shuffle(shuffled)
            states.append(_RestartState(
                deck_nonlands=shuffled[:NONLAND_DECK_SIZE],
                deck_lands=[],
                nonlands_remaining=shuffled[NONLAND_DECK_SIZE:],
                lands_remaining=list(land_pool),
            ))
        return states

    def _color_pair_states(
        self,
        pool_names: list[str],
        nonland_pool: list[int],
        land_pool: list[int],
    ) -> list[_RestartState]:
        """Build up to 10 restart states, one per color pair.

        For each pair, the initial 23 nonland cards are drawn from cards whose
        colors are a subset of the pair (colorless cards always qualify).
        ``nonlands_remaining`` and ``lands_remaining`` are the full pool minus
        the chosen 23 — the color filter applies only to the starting deck.

        Pairs without 23 eligible on-color nonland cards are skipped. If every pair
        is skipped (degenerate pool), falls back to one random restart so
        the build always returns a deck.
        """
        states: list[_RestartState] = []
        for pair in COLOR_PAIRS:
            on_color = [
                i for i in nonland_pool
                if card_colors(self._pool_embeddings[pool_names[i]]).issubset(pair)
            ]
            if len(on_color) < NONLAND_DECK_SIZE:
                continue
            random.shuffle(on_color)
            deck_nonlands = on_color[:NONLAND_DECK_SIZE]
            chosen = set(deck_nonlands)
            nonlands_remaining = [i for i in nonland_pool if i not in chosen]
            states.append(_RestartState(
                deck_nonlands=deck_nonlands,
                deck_lands=[],
                nonlands_remaining=nonlands_remaining,
                lands_remaining=list(land_pool),
            ))

        if not states:
            return self._random_restart_states(nonland_pool, land_pool, count=1)
        return states

    def _run_search(
        self, pool_arr: torch.Tensor, states: list[_RestartState],
    ) -> None:
        """Drive every restart in lockstep, sharing one forward per iteration.

        Each iteration concatenates the candidate batches of all still-active
        restarts into a single ``(sum_B, max_len)`` tensor scored in one
        forward pass. With ``--restarts 4``, this collapses four sequential
        200-iteration searches into one 200-iteration search whose
        per-iteration batch is up to 4× larger, amortizing GPU launch
        overhead and giving the scorer a much higher arithmetic intensity.
        """
        self._bootstrap_states(pool_arr, states)

        for t in range(self._max_iterations):
            T = self._temperature * (self._cooling ** t) if self._temperature > 0 else 0.0

            active_batches = _gather_active_batches(states)
            if not active_batches:
                break

            big_indices, big_mask = _concat_batches(active_batches)
            scores = self._score_batch(pool_arr, big_indices, big_mask)
            _dispatch_scores(active_batches, scores, T)

    def _bootstrap_states(
        self, pool_arr: torch.Tensor, states: list[_RestartState],
    ) -> None:
        """Score every restart's initial deck in a single batched forward."""
        base_lengths = [len(s.deck_nonlands) + len(s.deck_lands) for s in states]
        max_len = max(base_lengths)
        n = len(states)

        indices_np = np.zeros((n, max_len), dtype=np.int64)
        mask_np = np.zeros((n, max_len), dtype=bool)
        for i, s in enumerate(states):
            length = base_lengths[i]
            indices_np[i, :length] = s.deck_nonlands + s.deck_lands
            mask_np[i, :length] = True

        scores = self._score_batch(pool_arr, indices_np, mask_np).cpu().tolist()
        for s, score in zip(states, scores):
            s.start_at(float(score))

    def _partition_pool(self, pool_names: list[str]) -> tuple[list[int], list[int]]:
        nonlands: list[int] = []
        lands: list[int] = []
        for i, name in enumerate(pool_names):
            if is_land_embedding(self._pool_embeddings[name]):
                lands.append(i)
            else:
                nonlands.append(i)
        return nonlands, lands

    def _score_batch(
        self,
        pool_arr: torch.Tensor,
        indices_np: np.ndarray,
        mask_np: np.ndarray,
    ) -> torch.Tensor:
        """Score every row of ``(indices_np, mask_np)`` in a single forward.

        The matrices are built on CPU and transferred in one host→device copy.
        Building them directly on-device with ``torch.tensor(d, device=cuda)``
        inside a per-candidate loop launches B small host→device copies and
        dominates the per-iteration wall-clock at B ≈ 1000.
        """
        device = pool_arr.device
        indices = torch.from_numpy(indices_np).to(device, non_blocking=True)
        mask = torch.from_numpy(mask_np).to(device, non_blocking=True)
        cards = pool_arr[indices]
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda"),
        ):
            # pool_arr was normalized once at build start; skip the per-forward clone.
            return self._model.forward_prenormalized(cards, mask).squeeze(-1)


def _gather_active_batches(
    states: list[_RestartState],
) -> list[tuple[_RestartState, CandidateBatch]]:
    """Build the candidate batch for every still-active restart.

    Restarts whose enumeration produced no legal moves are marked
    finished and excluded from the returned list.
    """
    active: list[tuple[_RestartState, CandidateBatch]] = []
    for s in (s for s in states if not s.finished):
        batch = s.candidate_batch()
        s.finished = not batch.moves
        if batch.moves:
            active.append((s, batch))
    return active


def _concat_batches(
    active_batches: list[tuple[_RestartState, CandidateBatch]],
) -> tuple[np.ndarray, np.ndarray]:
    """Pad and concatenate per-restart batches into one ``(sum_B, max_len)`` pair.

    Restarts may produce different ``max_len`` values (a restart with
    room to add lands has one extra slot); the global ``max_len`` is
    their max, with shorter rows zero-padded and mask-padded.
    """
    max_len = max(batch.indices.shape[1] for _, batch in active_batches)
    total = sum(batch.size for _, batch in active_batches)

    big_indices = np.zeros((total, max_len), dtype=np.int64)
    big_mask = np.zeros((total, max_len), dtype=bool)
    offset = 0
    for _, batch in active_batches:
        B, L = batch.indices.shape
        big_indices[offset:offset + B, :L] = batch.indices
        big_mask[offset:offset + B, :L] = batch.mask
        offset += B
    return big_indices, big_mask


def _dispatch_scores(
    active_batches: list[tuple[_RestartState, CandidateBatch]],
    scores: torch.Tensor,
    T: float,
) -> None:
    """Give each active restart its slice of the scores to choose a move from."""
    offset = 0
    for s, batch in active_batches:
        s.take(scores[offset:offset + batch.size], batch, T)
        offset += batch.size


def _select_swap(scores: torch.Tensor, T: float) -> tuple[int, float]:
    """Return ``(index of move to apply, its score)``.

    At ``T == 0`` returns argmax (pure greedy). At ``T > 0`` samples
    from a softmax distribution with temperature T (Boltzmann sampling).
    Index and score are packed into a single host transfer to halve the
    per-iteration GPU↔CPU sync count.
    """
    if T <= 0.0:
        idx_t = scores.argmax()
    else:
        logits = scores.float() / T
        logits = logits - logits.max()
        probs = torch.exp(logits)
        probs = probs / probs.sum()
        idx_t = torch.multinomial(probs, 1).squeeze(0)
    chosen = scores[idx_t]
    idx_val, score_val = torch.stack([idx_t.float(), chosen.float()]).tolist()
    return int(idx_val), float(score_val)
