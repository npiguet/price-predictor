"""Typed-token draft-state reconstruction from a finished record (FR-017).

For a target pick ``(seat s, pack p, pick i)`` this rebuilds the four
mutually-exclusive token groups the agent sees — ``POOL`` / ``PACK`` /
``PASSED`` / ``TAKEN`` — plus per-card recency ``(packs_ago, pick_ago)``, by
walking the drafter's booster sightings through :mod:`draft.domain.draft_record`.
One pick at a time and by card name: the reference the other two producers of a
pick state are held to.
"""

from __future__ import annotations

from draft.domain.draft_record import DraftGeometry, DraftRecord
from draft.domain.pick_state._tokens import (
    TYPE_PACK,
    TYPE_PASSED,
    TYPE_POOL,
    TYPE_TAKEN,
    CardInstance,
    DraftState,
    PickPosition,
    RecencyClock,
)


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
