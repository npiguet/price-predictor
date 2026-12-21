"""Typed-token draft-state reconstruction (FR-017 … FR-021).

For a target pick ``(seat s, pack p, pick i)`` this rebuilds the four
mutually-exclusive token groups the agent sees — ``POOL`` / ``PACK`` /
``PASSED`` / ``TAKEN`` — plus per-card recency ``(packs_ago, pick_ago)``, by
walking the drafter's booster sightings through :mod:`draft.domain.draft_geometry`.
Pure domain logic, no torch.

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

from draft.domain.draft_geometry import DraftGeometry, DraftRecord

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


class _SeatWalk:
    """One drafter's booster sightings, walked chronologically: the token
    groups as they stand after each completed pick."""

    def __init__(self, record: DraftRecord, geometry: DraftGeometry, seat: int) -> None:
        self._record = record
        self._geometry = geometry
        self._seat = seat
        self.pool: list[str] = []  # self-drafted (multiset, ordered)
        self.taken: list[str] = []  # known taken by others (one per instance)
        # current-pack, unresolved: name -> last (pack, pick)
        self.passed: dict[str, tuple[int, int]] = {}
        # name -> last (pack, pick) in the drafter's pack
        self.last_seen: dict[str, tuple[int, int]] = {}

    def walk_to(self, pack: int, pick: int) -> None:
        """Walk completed picks up to (but excluding) the take at ``(pack, pick)``."""
        pack_size = self._geometry.pack_size
        for p in range(1, pack + 1):
            last_i = pack_size if p < pack else pick - 1
            for i in range(1, last_i + 1):
                self._complete_pick(p, i)
            if p < pack:
                self._flush_passed()

    def sight(self, p: int, i: int) -> list[str]:
        """The cards in the drafter's pack at ``(p, i)``, after resolving the
        wheel diff (FR-019a): when the booster was held ``pod_size`` picks ago,
        the cards the drafter passed from it that are gone now were taken by others."""
        k, offset = self._geometry.booster_for_pick(self._seat, p, i)
        picks = self._record.boosters[k].picks
        pod_size = self._geometry.pod_size
        if offset >= pod_size:
            for c in picks[offset - pod_size + 1: offset]:
                self.passed.pop(c, None)
                self.taken.append(c)  # taken by others; recency frozen at last sighting
        return picks[offset:]

    def _complete_pick(self, p: int, i: int) -> None:
        vis = self.sight(p, i)
        taken_card = vis[0]
        self.pool.append(taken_card)
        self.passed.pop(taken_card, None)
        for c in vis:
            self.last_seen[c] = (p, i)
        for c in vis[1:]:
            self.passed[c] = (p, i)

    def _flush_passed(self) -> None:
        """Pack boundary: flush remaining PASSED to TAKEN (FR-019b)."""
        self.taken.extend(self.passed)
        self.passed.clear()

    def instances(self, clock: RecencyClock, pack_actions: list[str]) -> list[CardInstance]:
        """Every typed token, in POOL, PACK, PASSED, TAKEN order, with its recency."""
        blocks = (
            (TYPE_POOL, self.pool),
            (TYPE_PACK, pack_actions),
            (TYPE_PASSED, self.passed),
            (TYPE_TAKEN, self.taken),
        )
        return [
            CardInstance(name, token_type, *clock.of(name))
            for token_type, names in blocks
            for name in names
        ]


def build_state(record: DraftRecord, geometry: DraftGeometry, at: PickPosition) -> DraftState:
    """Reconstruct the typed-token state for one target ``(seat, pack, pick)``.

    The returned ``pack_actions`` are the distinct legal actions in pick order;
    ``target_index`` points at the card actually taken (the model is
    permutation-equivariant over card tokens, so this order is not a positional leak).
    """
    walk = _SeatWalk(record, geometry, at.seat)
    walk.walk_to(at.pack, at.pick)

    # Snapshot last_seen *before* the target observation so recency is "prior to
    # this pick" (FR-021); the target sighting itself does not count.
    clock = RecencyClock(dict(walk.last_seen), at.pack, at.pick, geometry.pack_size)

    # Target observation. A wheeling target booster resolves its diff first;
    # survivors are the PACK below.
    vis_t = walk.sight(at.pack, at.pick)
    pack_actions = list(dict.fromkeys(vis_t))
    for c in pack_actions:
        walk.passed.pop(c, None)  # FR-019a survivor: was passed, now back in pack

    return DraftState(
        pack_number=at.pack,
        pick_number=at.pick,
        pack_actions=pack_actions,
        target_index=pack_actions.index(vis_t[0]),
        cards=walk.instances(clock, pack_actions),
    )
