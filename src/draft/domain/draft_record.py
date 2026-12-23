"""A recorded draft, the geometry its booster order pins, and each drafter's
pod-relative reward (FR-016).

A ``DraftRecord`` is self-contained: the *ordering* of its ``boosters`` array
plus a small set of fixed conventions pins which seat made every pick, with no
external state. This module is the single owner of those conventions: whatever
reads a drafter's picks or pool out of a draft goes through it.

Conventions (all 0-indexed seats; packs and picks are 1-indexed in the public
API to match the spec's prose):

- ``pod_size = len(drafters)``, ``packs = len(boosters) / pod_size``,
  ``pack_size P = len(boosters[0].picks)`` — derived, never stored.
- ``boosters[k]`` belongs to ``pack_number = floor(k / pod_size) + 1`` and was
  *opened* by ``opening_seat = k mod pod_size``.
- Passing direction ``dir_p`` is ``+1`` for packs 1 & 3 (odd, pass left) and
  ``-1`` for pack 2 (even, pass right). The pick at 0-indexed position ``j`` of
  ``boosters[k]`` was made by seat ``(opening_seat + j * dir_p) mod pod_size``.

"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Booster", "Drafter", "DraftGeometry", "DraftRecord", "leave_one_out_rewards"]


@dataclass(frozen=True, slots=True)
class Drafter:
    """One drafter of the pod (``drafters[i]`` of a record, ``i`` its seat): its
    agent's name, and the deck built from its draft pool with that deck's deck
    score (an empty deck and no score when no legal deck could be built)."""

    agent: str
    deck: list[str]
    deck_score: float | None


@dataclass(frozen=True, slots=True)
class Booster:
    """One opened pack (``boosters[k]`` of a record).

    ``picks`` is the cards in the order they were drafted from this physical
    pack, fully drained so ``len(picks) == pack_size``.
    """

    set_code: str
    picks: list[str]


@dataclass(frozen=True, slots=True)
class DraftRecord:
    """One JSONL line: a complete, self-contained draft (data-model §1)."""

    draft_id: str
    run_id: str
    timestamp: str
    drafters: list[Drafter]
    boosters: list[Booster]


@dataclass(frozen=True, slots=True)
class DraftGeometry:
    """Derived sizes for one draft, plus the forward/inverse pick maps.

    Construct via :meth:`from_record` (or directly from sizes). All seat
    indices are 0-based; ``pack`` and ``pick`` arguments are 1-based.
    """

    pod_size: int
    packs: int
    pack_size: int

    @classmethod
    def from_record(cls, record: DraftRecord) -> "DraftGeometry":
        return cls.of_pod(len(record.drafters), record.boosters)

    @classmethod
    def of_pod(cls, pod_size: int, boosters: list[Booster]) -> "DraftGeometry":
        """The geometry of a pod of ``pod_size`` that opened ``boosters``."""
        n_boosters = len(boosters)
        if pod_size == 0:
            raise ValueError("DraftRecord has no drafters")
        if n_boosters % pod_size != 0:
            raise ValueError(
                f"boosters ({n_boosters}) is not a multiple of pod_size "
                f"({pod_size}); record geometry is inconsistent"
            )
        packs = n_boosters // pod_size
        pack_size = len(boosters[0].picks)
        return cls(pod_size=pod_size, packs=packs, pack_size=pack_size)

    # -- forward map (booster index → pack / opening seat / pick author) ----- #

    def pack_number(self, booster_index: int) -> int:
        """1-based pack number of ``boosters[booster_index]``."""
        return booster_index // self.pod_size + 1

    def opening_seat(self, booster_index: int) -> int:
        """0-based seat that opened ``boosters[booster_index]``."""
        return booster_index % self.pod_size

    @staticmethod
    def direction(pack_number: int) -> int:
        """Passing direction ``dir_p``: +1 for odd packs (1, 3, …), -1 for even."""
        return 1 if pack_number % 2 == 1 else -1

    def seat_of_pick(self, booster_index: int, offset: int) -> int:
        """0-based seat that made the pick at 0-based ``offset`` of a booster."""
        dir_p = self.direction(self.pack_number(booster_index))
        return (self.opening_seat(booster_index) + offset * dir_p) % self.pod_size

    # -- inverse map ((seat, pack, pick) → booster index + offset) ----------- #

    def booster_for_pick(self, seat: int, pack: int, pick: int) -> tuple[int, int]:
        """Booster index + 0-based offset for a target ``(seat, pack, pick)``.

        ``pack`` and ``pick`` are 1-based. Returns ``(booster_index, offset)``
        where ``offset = pick - 1`` and the booster is the physical pack seat
        ``seat`` is holding at that pick.
        """
        if not 1 <= pack <= self.packs:
            raise ValueError(f"pack {pack} out of range 1..{self.packs}")
        if not 1 <= pick <= self.pack_size:
            raise ValueError(f"pick {pick} out of range 1..{self.pack_size}")
        offset = pick - 1
        dir_p = self.direction(pack)
        s_open = (seat - offset * dir_p) % self.pod_size
        booster_index = (pack - 1) * self.pod_size + s_open
        return booster_index, offset

    def legal_actions(
        self, record: DraftRecord, seat: int, pack: int, pick: int,
    ) -> list[str]:
        """Cards still in the pack when ``seat`` makes ``(pack, pick)``.

        The legal action set is ``boosters[k].picks[offset:]`` — the card taken
        at this pick plus every card passed on (drafted later from this pack).
        """
        k, offset = self.booster_for_pick(seat, pack, pick)
        return list(record.boosters[k].picks[offset:])

    def taken_card(
        self, record: DraftRecord, seat: int, pack: int, pick: int,
    ) -> str:
        """The card ``seat`` actually took at ``(pack, pick)``."""
        k, offset = self.booster_for_pick(seat, pack, pick)
        return record.boosters[k].picks[offset]

    def draft_pool(self, record: DraftRecord, seat: int) -> list[str]:
        """Reconstruct one drafter's full draft pool (``packs × pack_size`` cards).

        Walks every booster position and collects the cards this seat authored,
        in (pack, pick) order.
        """
        return self._pool_of(record.boosters, seat)

    def draft_pools(self, boosters: list[Booster]) -> list[list[str]]:
        """Every seat's draft pool, in seat order, from the boosters alone: what a
        draft that has no record yet is labeled from."""
        return [self._pool_of(boosters, seat) for seat in range(self.pod_size)]

    def _pool_of(self, boosters: list[Booster], seat: int) -> list[str]:
        pool: list[str] = []
        for pack in range(1, self.packs + 1):
            for pick in range(1, self.pack_size + 1):
                k, offset = self.booster_for_pick(seat, pack, pick)
                pool.append(boosters[k].picks[offset])
        return pool


def leave_one_out_rewards(record: DraftRecord) -> list[float | None]:
    """Per-drafter ``deck_score − mean(other non-failed deck_scores)``.

    The pod-relative (RLOO / group-baseline) reward. A drafter with a failed build
    (``deck_score is None``) yields ``None`` and is excluded from every other
    drafter's baseline.
    """
    scores = [s.deck_score for s in record.drafters]
    rewards: list[float | None] = []
    for i, score in enumerate(scores):
        if score is None:
            rewards.append(None)
            continue
        others = [s for j, s in enumerate(scores) if j != i and s is not None]
        mean_others = sum(others) / len(others) if others else 0.0
        rewards.append(score - mean_others)
    return rewards
