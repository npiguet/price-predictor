"""The typed tokens of a pick state and their recency (FR-018 … FR-021).

Token-type lifecycle (data-model §3):

- ``POOL``   — cards the drafter itself drafted; accumulates across all packs.
- ``PACK``   — the legal actions at this pick (cards currently in the held
  pack); reset each pick.
- ``PASSED`` — cards the drafter saw earlier *this pack* and passed, whose fate is
  not yet known; emptied at every pack boundary.
- ``TAKEN``  — cards the drafter knows were taken by *others*; accumulates across
  the draft. Cards enter ``TAKEN`` via (a) a wheel diff — when a booster the
  drafter already saw returns, the cards it passed that are now gone were taken by
  others (FR-019a) — and (b) a pack-end flush — anything still in ``PASSED``
  when a pack is exhausted (FR-019b). Wheel *survivors* (still present on
  return) re-enter ``PACK`` instead.

Recency (FR-021):

- ``packs_ago ∈ {0,1,2}`` = packs since the card was last in the drafter's pack
  (``0`` = this pack, wheel-capable), capped at 2.
- ``pick_ago ∈ {0,…,P-1}`` = picks since the card was last in the drafter's pack
  *prior to this pick* (``0`` if never before), and **frozen** at its
  end-of-pack value (``P - last_pick``) once ``packs_ago ≥ 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

# Token-type indices (one-hot order: POOL, PACK, PASSED, TAKEN — data-model §3).
TYPE_POOL = 0
TYPE_PACK = 1
TYPE_PASSED = 2
TYPE_TAKEN = 3
NUM_TYPES = 4

_PACKS_AGO_CAP = 2  # packs_ago ∈ {0,1,2}


@dataclass(frozen=True, slots=True)
class CardInstance:
    """One observed card instance, in exactly one type at a time (FR-018)."""

    name: str
    token_type: int          # TYPE_POOL / TYPE_PACK / TYPE_PASSED / TYPE_TAKEN
    packs_ago: int           # {0,1,2}
    pick_ago: int            # {0,…,P-1}


@dataclass(frozen=True, slots=True)
class DraftState:
    """Reconstructed typed-token state for one ``(seat, pack, pick)`` example."""

    pack_number: int             # 1-based
    pick_number: int             # 1-based
    pack_actions: list[str]      # distinct PACK card names, in pick order
    target_index: int            # index into pack_actions of the card taken
    cards: list[CardInstance]    # POOL ∪ PACK ∪ PASSED ∪ TAKEN instances

    @property
    def pack_instances(self) -> list[CardInstance]:
        return [c for c in self.cards if c.token_type == TYPE_PACK]


@dataclass(frozen=True, slots=True)
class PickPosition:
    """Where one draft pick happens: the drafter's seat (0-based), the pack
    number and the pick number within that pack (both 1-based)."""

    seat: int
    pack: int
    pick: int


@dataclass(frozen=True, slots=True)
class RecencyClock:
    """The recency of every card at one target pick (FR-021), read from where
    each card was last in the drafter's pack *before* that pick."""

    prior_last_seen: dict[str, tuple[int, int]]  # name -> last (pack, pick)
    target_pack: int
    target_pick: int
    pack_size: int

    def of(self, name: str) -> tuple[int, int]:
        """Compute ``(packs_ago, pick_ago)`` of ``name``."""
        if name not in self.prior_last_seen:
            return 0, 0  # never in the drafter's pack before this pick (fresh PACK card)
        last_pack, last_pick = self.prior_last_seen[name]
        packs_ago = min(_PACKS_AGO_CAP, self.target_pack - last_pack)
        if packs_ago == 0:
            pick_ago = self.target_pick - last_pick
        else:
            # Frozen at the end-of-source-pack staleness (picks remaining after the
            # last sighting in that pack), independent of the current pick number.
            pick_ago = self.pack_size - last_pick
        pick_ago = max(0, min(self.pack_size - 1, pick_ago))
        return packs_ago, pick_ago
