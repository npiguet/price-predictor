"""D4 — is colour commitment a fixed rule or a clock-dependent one?

The causal version of "does its pool change its pick". A receiver state supplies
the pack and the clock; a donor drafter drawn from a *different draft at the same
``(pack, pick)``* supplies the POOL block. Everything else is held fixed, so the
same physical card is scored against several different pools with its pack, its
recency and its pick number untouched.

Estimator. For one receiver state and one card in its pack, the D donor pools
give D observations of that card's centred logit against the donor pool's
fraction of the card's own colour. Demeaning within ``(state, card)`` and pooling
the slope gives a within-card fixed-effect estimate: card identity, pack
composition and clock all cancel, and what is left is the pool's causal pull.

The hypothesis is not that the pull exists — a two-colour drafter must have one,
and gen-1 inherited Forge's committed-colour bonus. It is that the pull **grows
with the clock**. A terminal, time-symmetric reward never states that an early
break is cheaper than a late one, so a slope that rises across the draft is
sequential policy rather than transmitted taste.

Usage
-----
    python scripts/draft_probes/d4_commitment.py --receivers 250 --donors 8
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    PACK_SIZE,
    CardTable,
    PickSample,
    colour_split,
    iter_corpus_states,
    iter_runners,
    payload_of,
    pool_colour_fraction,
    transplant_pool,
)

from draft.application.draft_pick_states import RawPickState
from draft.domain.draft_state import TYPE_POOL
from price_predictor.domain.value_objects import WUBRG

# What this script writes into --out-dir.
OUTPUT = "d4_commitment.json"
# Absolute pick indices across the draft.
CLOCKS = [3, 8, 16, 23, 31, 38, 43]
# A (state, card) cell enters the pooled slope only with this many donor pools,
# and only when their colour fractions vary (sum of squared deviations above this).
MIN_CELL_DONORS = 3
MIN_CELL_VARIANCE = 1e-9


def clock_to_pp(t: int) -> tuple[int, int]:
    """An absolute pick index as ``(pack, pick)``."""
    return (t - 1) // PACK_SIZE + 1, (t - 1) % PACK_SIZE + 1


@dataclass(frozen=True)
class Transplant:
    """One work item: a receiver state at ``clock`` with a donor's POOL spliced
    in, and the donor pool's WUBRG colour fraction."""

    clock: int
    receiver: PickSample
    receiver_no: int  # the receiver's place among its clock's receivers
    donor: RawPickState
    frac: np.ndarray

    @property
    def pool_token_share(self) -> float:
        """The donor POOL's share of the donor state's tokens."""
        n_pool = int((self.donor.type_idx == TYPE_POOL).sum())
        return n_pool / max(1, int(self.donor.type_idx.shape[0]))

    def cell(self, j: int) -> tuple:
        """The (state, card) cell of the receiver's ``j``-th pack card."""
        return self.receiver.draft_id, self.receiver.seat, self.receiver_no, j


@dataclass(frozen=True)
class DonorDraw:
    """Which receivers each clock keeps, and the donors drawn for each."""

    receivers: int
    donors: int
    rng: random.Random

    def transplants(self, t: int, pool: list[PickSample],
                    fraction: Callable[[RawPickState], np.ndarray]) -> list[Transplant]:
        """The work items of clock ``t``: each kept receiver with donors from
        other drafts at the same clock; none when the clock has too few states."""
        if len(pool) < self.donors + 1:
            return []
        work = []
        for receiver_no, recv in enumerate(self._receivers(pool)):
            others = [d for d in pool if d.draft_id != recv.draft_id]
            if len(others) < self.donors:
                continue
            work.extend(Transplant(t, recv, receiver_no, donor.state, fraction(donor.state))
                        for donor in self.rng.sample(others, self.donors))
        return work

    def _receivers(self, pool: list[PickSample]) -> list[PickSample]:
        return pool if len(pool) <= self.receivers else self.rng.sample(pool, self.receivers)


Cells = dict[tuple, list[tuple[float, float]]]


@dataclass
class Pull:
    """One model's observations per clock: in each (state, card) cell, the donor
    pool's share of the card's own colours (``own``) or of the colours it lacks
    (``other``, the placebo) against the card's centred logit."""

    own: dict[int, Cells] = field(default_factory=lambda: {t: defaultdict(list) for t in CLOCKS})
    other: dict[int, Cells] = field(default_factory=lambda: {t: defaultdict(list) for t in CLOCKS})
    share: dict[int, list[float]] = field(default_factory=lambda: {t: [] for t in CLOCKS})

    def add(self, item: Transplant, logits: np.ndarray, colours: ColourResolver) -> None:
        centred = logits - logits.mean()
        self.share[item.clock].append(item.pool_token_share)
        for j, name in enumerate(item.receiver.pack_names):
            ids = colours(name)
            if ids:  # colourless: no colour to match on
                self._add_card(item, j, ids, float(centred[j]))

    def _add_card(self, item: Transplant, j: int, ids: frozenset, logit: float) -> None:
        # The placebo shares every nuisance the real arm has (same donors, same
        # pack, same clock) and differs only in whether the colour is the
        # card's, so a slope on it would mean the estimator reads pool quality.
        key = item.cell(j)
        self.own[item.clock][key].append((float(colour_split(ids) @ item.frac), logit))
        off = frozenset(WUBRG) - ids
        if off:
            self.other[item.clock][key].append((float(colour_split(off) @ item.frac), logit))


def _cell_fit(cell: list[tuple[float, float]]) -> tuple[float, float, float] | None:
    """A cell's within-cell cross-product and sum of squares of the pool share,
    and the share's spread; None when the cell carries no slope."""
    if len(cell) < MIN_CELL_DONORS:
        return None
    f = np.array([a for a, _ in cell])
    y = np.array([b for _, b in cell])
    fd, yd = f - f.mean(), y - y.mean()
    v = float((fd * fd).sum())
    if v < MIN_CELL_VARIANCE:
        return None
    return float((fd * yd).sum()), v, float(f.max() - f.min())


def slope_of(cells: Cells) -> tuple[float, int, float]:
    """The within-cell (fixed-effect) slope pooled over the cells, how many
    cells carry it, and their mean share spread."""
    fits = [fit for fit in map(_cell_fit, cells.values()) if fit is not None]
    if not fits:
        return float("nan"), 0, float("nan")
    num = den = 0.0
    for cross, var, _ in fits:
        num += cross
        den += var
    return num / den, len(fits), float(np.mean([spread for *_, spread in fits]))


@dataclass(frozen=True)
class ClockSlope:
    """One model's pull toward the pool's colours at one clock: a row of the output."""

    clock: int
    slope: float
    placebo_slope: float
    cells: int
    mean_frac_spread: float
    pool_token_share: float


def clock_slopes(pull: Pull) -> list[ClockSlope]:
    """One row per clock with at least one cell carrying a slope."""
    rows = []
    for t in CLOCKS:
        slope, n_cells, spread = slope_of(pull.own[t])
        if n_cells:
            rows.append(ClockSlope(t, slope, slope_of(pull.other[t])[0], n_cells, spread,
                                   float(np.mean(pull.share[t]))))
    return rows


def print_slopes(gen: str, rows: Sequence[ClockSlope]) -> None:
    print(f"\n=== {gen} — logit pull per unit of pool colour share ===")
    for r in rows:
        print(f"  pick {r.clock:2d}  own-colour {r.slope:+7.3f}"
              f"  other-colour {r.placebo_slope:+7.3f}"
              f"  (cells {r.cells}, spread {r.mean_frac_spread:.3f},"
              f" POOL share of tokens {r.pool_token_share:.3f})")


def states_by_clock(args: argparse.Namespace,
                    table: CardTable) -> dict[tuple[int, int], list[PickSample]]:
    """Every drafter's recorded state at each clock of ``CLOCKS``, by ``(pack, pick)``."""
    wanted_pp = sorted({clock_to_pp(t) for t in CLOCKS})
    by_clock: dict[tuple[int, int], list[PickSample]] = defaultdict(list)
    for s in iter_corpus_states(args.corpus, table, dpl.StateFilter(
            clocks=wanted_pp, limit_drafts=args.limit_drafts)):
        by_clock[(s.state.pack_number, s.state.pick_number)].append(s)
    print("states per clock: "
          + ", ".join(f"{k}:{len(v)}" for k, v in sorted(by_clock.items())))
    return by_clock


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=250)
    ap.add_argument("--receivers", type=int, default=250)
    ap.add_argument("--donors", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    table = CardTable(args.cards_path)
    colours = ColourResolver(args.cards_path)
    by_clock = states_by_clock(args, table)
    colour_of_row = [colours(n) for n in table.names]

    # Build the (receiver, donor) work list once; every model sees the same one.
    draw = DonorDraw(args.receivers, args.donors, random.Random(args.seed))
    work = [item for t in CLOCKS for item in draw.transplants(
        t, by_clock[clock_to_pp(t)], lambda donor: pool_colour_fraction(donor, colour_of_row))]
    print(f"{len(work)} (receiver, donor) pairs")
    # Each work item is its receiver carrying the donor state whose POOL is spliced in.
    samples = [item.receiver.carrying(item.donor) for item in work]

    results = {}
    for gen, runner in iter_runners(table, args.batch, dpl.agents(args)):
        pull = Pull()
        for item, logits in zip(work, runner.logits(samples, transplant_pool(payload_of))):
            pull.add(item, logits, colours)
        rows = clock_slopes(pull)
        results[gen] = [asdict(r) for r in rows]
        print_slopes(gen, rows)

    write_json(args.out_dir / OUTPUT,
               {"clocks": CLOCKS, "n_pairs": len(work), "models": results})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
