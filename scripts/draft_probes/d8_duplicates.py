"""D8 — does a card already in the pool change what the same card is worth?

The scorer prices a second copy of a card exactly like the first, so no gradient
toward or against redundancy ever reached the policy. Whatever the draft agent
does about duplicates is therefore either inherited from Forge or an accident of
the architecture, and the size of the effect bounds how finely the policy reads
its own pool at all.

The probe is a two-arm causal edit on the same state. Two cards `X` and `Y` are
chosen from the pack, matched on colour identity and as close as possible in the
model's own base logit. One pool slot is then overwritten, in one arm with a copy
of `X` and in the other with a copy of `Y`. The arms differ only in which of two
near-equivalent cards the drafter is now holding, so the pool's size, its recency
tags, its colour mix and the whole pack are identical between them.

Three quantities come out of the pair:

- the **duplicate effect** on `X`, its centred logit in the `X` arm minus its
  centred logit in the `Y` arm;
- the **mirror**, the same measured on `Y` with the arms swapped, which estimates
  the same quantity from the other side and has to agree in sign;
- a **placebo** on a third pack card `Z` that neither arm copied, which has to be
  near zero if the effect is about the copied card rather than about the edit.

A dose ladder repeats the edit over 1, 2 and 3 pool slots. Reading the effect by
position in the draft tests the one prediction the reward cannot state: late in a
draft a second copy displaces a card the drafter already owns, so a policy that had
learned the deck-building consequence would price it *down*.

Usage
-----
    python scripts/draft_probes/d8_duplicates.py --limit-drafts 150
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import write_json
from _lib.markdown import num, print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import mean_se
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    PACK_SIZE,
    CardTable,
    PickSample,
    absolute_pick,
    iter_corpus_states,
    iter_runners,
    payload_of,
)

from draft.domain.draft_state import TYPE_POOL

# What this script writes into --out-dir.
OUTPUT = "d8_duplicates.json"
# The one model whose base logits choose every state's X/Y pair.
REFERENCE = "gen4"
# A pack or similarity bucket is reported only when it holds more than this
# many readings (each pair gives two: from X and from Y).
MIN_BUCKET = 50
PACKS = (1, 2, 3)
# The similarity buckets' edges: the quartiles of the X/Y cosine.
SIMILARITY_QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)


def write_slots(slots: list[int], row: int):
    """Overwrite the given POOL token positions with one card row."""
    def apply(sample):
        st = sample.state
        idx = st.card_idx.copy()
        idx[slots] = row
        return replace(st, card_idx=idx)
    return apply


def mean_se_n(values) -> dict:
    mean, se, n = mean_se(values)
    return {"mean": mean, "se": se, "n": n}


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-dose", type=int, default=3)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


@dataclass(frozen=True)
class Pair:
    """One state's two-arm edit: the matched pack cards X and Y (indices into
    its pack), the placebo card Z, and the pool slots either arm overwrites."""

    sample: PickSample
    x: int
    y: int
    z: int
    gap: float
    cos: float
    slots: list[int]
    x_row: int
    y_row: int
    pick: int

    def arm(self, dose: int, row: int) -> PickSample:
        """The state with its first ``dose`` slots holding card ``row``, as a
        work item :func:`payload_of` runs."""
        return self.sample.carrying(write_slots(self.slots[:dose], row)(self.sample))


def choose_pair(ids: list[frozenset], logits: np.ndarray) -> tuple[float, int, int] | None:
    """The coloured pack pair of one colour identity closest in base logit, as
    ``(gap, i, j)``; the first in pack order wins a tie. None when no two
    coloured cards share an identity."""
    pairs = ((abs(float(logits[i] - logits[j])), i, j)
             for i, j in combinations(range(len(ids)), 2)
             if ids[i] and ids[j] == ids[i])
    return min(pairs, key=lambda p: p[0], default=None)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


@dataclass
class PairMaker:
    """Builds each state's :class:`Pair`; the slot shuffles draw from ``rng``
    in state order, one per state that has a pair and a placebo."""

    table: CardTable
    colours: ColourResolver
    rng: random.Random
    max_dose: int

    def __post_init__(self) -> None:
        self.mat = self.table.matrix()

    def pair(self, s: PickSample, logits: np.ndarray) -> Pair | None:
        best = choose_pair([self.colours(n) for n in s.pack_names], logits)
        if best is None:
            return None
        gap, i, j = best
        z = next((k for k in range(len(s.pack_names))
                  if k not in (i, j) and self.colours(s.pack_names[k])), None)
        if z is None:
            return None
        pool_slots = list(np.flatnonzero(s.state.type_idx == TYPE_POOL))
        self.rng.shuffle(pool_slots)
        xr = int(self.table.index(s.pack_names[i]))
        yr = int(self.table.index(s.pack_names[j]))
        return Pair(s, i, j, z, gap, cosine(self.mat[xr], self.mat[yr]),
                    [int(p) for p in pool_slots[:self.max_dose]], xr, yr,
                    absolute_pick(s.state))


def candidate_states(args: argparse.Namespace, table: CardTable) -> list[PickSample]:
    """The gen-4 states with pool slots for every dose plus two, and four pack cards."""
    return [
        s for s in iter_corpus_states(args.corpus, table, dpl.StateFilter(
            labels=["gen4"], limit_drafts=args.limit_drafts))
        if int((s.state.type_idx == TYPE_POOL).sum()) >= args.max_dose + 2
        and len(s.pack_names) >= 4
    ]


def build_pairs(args: argparse.Namespace, table: CardTable, models: dict[str, Path]) -> list[Pair]:
    """Every candidate state's pair, chosen on the reference model's logits."""
    base_samples = candidate_states(args, table)
    print(f"{len(base_samples)} candidate states")
    # One reference model picks the X/Y pair, so every model is asked about the
    # same pair and the choice cannot favour any of them.
    _, ref = next(iter_runners(table, args.batch, {REFERENCE: models[REFERENCE]}))
    base_logits = ref.logits(base_samples)
    del ref
    maker = PairMaker(table, ColourResolver(args.cards_path), random.Random(args.seed),
                      args.max_dose)
    pairs = [p for s, lg in zip(base_samples, base_logits)
             if (p := maker.pair(s, lg)) is not None]
    print(f"{len(pairs)} states with a colour-matched pack pair; "
          f"median base-logit gap {np.median([p.gap for p in pairs]):.3f}")
    return pairs


@dataclass
class Readings:
    """One model at one dose: the duplicate effect read from X and from Y, the
    placebo on Z, and each pair's pick and X/Y similarity."""

    eff_x: list[float] = field(default_factory=list)
    eff_y: list[float] = field(default_factory=list)
    placebo: list[float] = field(default_factory=list)
    picks: list[int] = field(default_factory=list)
    sims: list[float] = field(default_factory=list)

    def add(self, pair: Pair, lx: np.ndarray, ly: np.ndarray) -> None:
        ca, cb = lx - lx.mean(), ly - ly.mean()
        self.eff_x.append(float(ca[pair.x] - cb[pair.x]))
        self.eff_y.append(float(cb[pair.y] - ca[pair.y]))
        self.placebo.append(float(ca[pair.z] - cb[pair.z]))
        self.picks.append(pair.pick)
        self.sims.append(pair.cos)


def read_dose(runner, pairs: list[Pair], dose: int) -> Readings:
    """Both arms of every pair at ``dose`` copies through one model."""
    lx = runner.logits([p.arm(dose, p.x_row) for p in pairs], payload_of)
    ly = runner.logits([p.arm(dose, p.y_row) for p in pairs], payload_of)
    readings = Readings()
    for pair, a, b in zip(pairs, lx, ly):
        readings.add(pair, a, b)
    return readings


def by_pack(eff: np.ndarray, picks: np.ndarray) -> dict[str, dict]:
    pack_of = (picks - 1) // PACK_SIZE + 1
    return {f"pack {k}": mean_se_n(eff[pack_of == k]) for k in PACKS
            if (pack_of == k).sum() > MIN_BUCKET}


@dataclass(frozen=True)
class SimilarityBucket:
    """The effect of one copy over the pairs in one X/Y cosine range."""

    cos_lo: float
    cos_hi: float
    mean: float
    se: float
    n: int


def by_similarity(eff: np.ndarray, sims: np.ndarray) -> list[SimilarityBucket]:
    """The effect per quartile of the X/Y cosine.

    Arm Y writes a colour- and logit-matched card, not an embedding twin, so
    part of the rise on X could be "my pool now looks more like X" rather than
    "I already own X". Splitting by how close Y sits to X in embedding space
    separates the two: a pure similarity effect has to shrink toward zero as Y
    approaches X.
    """
    qs = np.quantile(sims, SIMILARITY_QUANTILES)
    masks = [(lo, hi, (sims >= lo) & (sims <= hi)) for lo, hi in zip(qs[:-1], qs[1:])]
    return [SimilarityBucket(float(lo), float(hi), *mean_se(eff[m]))
            for lo, hi, m in masks if m.sum() > MIN_BUCKET]


@dataclass(frozen=True)
class DoseRow:
    """One model at one dose: a row of the output."""

    effect_mean: float
    effect_se: float
    effect_x: float
    effect_y: float
    placebo_mean: float
    placebo_se: float
    n_pairs: int
    by_pack: dict[str, dict]
    by_similarity: list[SimilarityBucket]

    @classmethod
    def read(cls, row: dict) -> DoseRow:
        """A row as the output holds it, its similarity buckets typed again."""
        return cls(**{**row, "by_similarity": [SimilarityBucket(**b)
                                                for b in row["by_similarity"]]})


def dose_result(r: Readings, n_pairs: int) -> DoseRow:
    """One dose's row: the pooled X and Y effect, its parts, the placebo, and
    the effect by pack and by X/Y similarity."""
    eff = np.array(r.eff_x + r.eff_y)
    effect, placebo = mean_se_n(eff), mean_se_n(r.placebo)
    return DoseRow(
        effect_mean=effect["mean"],
        effect_se=effect["se"],
        effect_x=float(np.mean(r.eff_x)),
        effect_y=float(np.mean(r.eff_y)),
        placebo_mean=placebo["mean"],
        placebo_se=placebo["se"],
        n_pairs=n_pairs,
        by_pack=by_pack(eff, np.array(r.picks + r.picks)),
        by_similarity=by_similarity(eff, np.array(r.sims + r.sims)),
    )


def _pack_cells(by_pack_row: dict[str, dict]) -> list[str]:
    return [f"{by_pack_row[k]['mean']:+.4f}" if k in by_pack_row else "-"
            for k in ("pack 1", "pack 2", "pack 3")]


def print_model(gen: str, per_dose: dict[int, DoseRow]) -> None:
    print(f"\n=== {gen} — logit change on a card already in the pool ===")
    print_table(["copies", "effect", "se", "from X", "from Y", "placebo", "p1", "p2", "p3"],
                [[dose, f"{r.effect_mean:+.4f}", num(r.effect_se),
                  f"{r.effect_x:+.4f}", f"{r.effect_y:+.4f}",
                  f"{r.placebo_mean:+.4f}"] + _pack_cells(r.by_pack)
                 for dose, r in per_dose.items()], "r" * 9)
    sim = per_dose[1].by_similarity
    if sim:
        print("  one copy, by how close the control card sits to it: "
              + ", ".join(f"cos {b.cos_lo:.2f}-{b.cos_hi:.2f}: "
                          f"{b.mean:+.4f}" for b in sim))


def run(args: argparse.Namespace) -> None:
    models = dpl.agents(args)
    table = CardTable(args.cards_path)
    pairs = build_pairs(args, table, models)

    results = {}
    for gen, runner in iter_runners(table, args.batch, models):
        per_dose = {dose: dose_result(read_dose(runner, pairs, dose), len(pairs))
                    for dose in range(1, args.max_dose + 1)}
        print_model(gen, per_dose)
        results[gen] = {dose: asdict(row) for dose, row in per_dose.items()}

    write_json(args.out_dir / OUTPUT, {"n_states": len(pairs), "models": results})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
