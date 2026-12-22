"""D7 — what the CONTEXT token knows, and when it knows it.

An auxiliary head fitted to a token the deployed policy never reads. The trunk
puts one ``CONTEXT`` token in front of the cards; the policy head reads only the
``PACK`` positions, and gen-3/gen-4 carry the critic head untrained. So the
CONTEXT token's output is a summary the agent computes and then discards, which
makes it the honest place to ask what the model has worked out about the draft.

Three targets, fitted by ridge on a draft-disjoint split and read off pick by
pick:

- **the drafter's eventual two colours** — five one-vs-rest ridge probes, scored by
  AUC. Asks when commitment is represented, and whether it is represented before
  the pool itself reveals it.
- **the drafter's final pod-relative `deck_score`** — the exact quantity GRPO
  optimised, and the one the untrained critic head would have carried. A trunk
  that predicts it carries the critic's estimate without a trained critic.
- **the pool's current colour fractions** — the control. The model can read this
  straight off its own POOL tokens, so it bounds what "the probe can decode X"
  is worth.

Usage
-----
    python scripts/draft_probes/d7_contextprobe.py --limit-drafts 300
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import auc, weighted_r2
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    CardTable,
    PickSample,
    absolute_pick,
    deck_lane,
    iter_corpus_records,
    iter_corpus_states,
    iter_runners,
    pool_colour_fraction,
)

from cards.domain.mana_cost import WUBRG
from draft.application.draft_training_common import leave_one_out_rewards

PROBED = ("gen1", "gen3", "gen4")
RIDGE_ALPHA = 30.0
# What this script writes into --out-dir.
OUTPUT = "d7_contextprobe.json"
# The absolute-pick windows the probes are fitted and read in, inclusive.
BUCKETS = [(1, 5), (6, 10), (11, 15), (16, 22), (23, 30), (31, 38), (39, 45)]
# Every VALIDATION_EVERY-th draft (in draft-id order) is in the validation set, which makes
# a draft-disjoint 25 % validation set.
VALIDATION_EVERY = 4
# A window is fitted only with at least this many training and validation states.
MIN_TRAINING, MIN_VALIDATION = 200, 100


def ridge_readout(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    """A ridge fit on the training rows, read off the validation rows."""
    return Ridge(alpha=RIDGE_ALPHA).fit(X_tr, y_tr).predict(X_va)


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap, PROBED)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--labels", default="gen4")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


DrafterKey = tuple[str, int]


@dataclass(frozen=True)
class DrafterTargets:
    """Per scored drafter: its eventual two colours (a WUBRG 0/1 vector) and its
    pod-relative reward."""

    final_colours: dict[DrafterKey, np.ndarray]
    reward: dict[DrafterKey, float]


def drafter_targets(args: argparse.Namespace, colours: ColourResolver) -> DrafterTargets:
    targets = DrafterTargets({}, {})
    for rec in iter_corpus_records(args.corpus, args.limit_drafts):
        loo = leave_one_out_rewards(rec)
        scored = [(i, drafter) for i, drafter in enumerate(rec.drafters)
                  if drafter.deck and drafter.deck_score is not None]
        for i, drafter in scored:
            top = deck_lane(drafter.deck, colours)
            targets.final_colours[(rec.draft_id, i)] = np.array(
                [1.0 if c in top else 0.0 for c in WUBRG], dtype=np.float32)
            targets.reward[(rec.draft_id, i)] = loo[i]
    return targets


@dataclass(frozen=True)
class ProbeData:
    """Per state: the three targets, its absolute pick, and whether its draft is
    in the validation set."""

    y_col: np.ndarray
    y_rew: np.ndarray
    pool_frac: np.ndarray
    pick_abs: np.ndarray
    is_validation: np.ndarray

    @classmethod
    def of(cls, samples: list[PickSample], targets: DrafterTargets,
           colour_of_row: list[frozenset]) -> ProbeData:
        draft_ids = sorted({s.draft_id for s in samples})
        validation_ids = set(draft_ids[::VALIDATION_EVERY])
        return cls(
            y_col=np.stack([targets.final_colours[(s.draft_id, s.seat)] for s in samples]),
            y_rew=np.array([targets.reward[(s.draft_id, s.seat)] for s in samples],
                           dtype=np.float32),
            pool_frac=np.array([pool_colour_fraction(s.state, colour_of_row) for s in samples],
                               dtype=np.float32),
            pick_abs=np.array([absolute_pick(s.state) for s in samples]),
            is_validation=np.array([s.draft_id in validation_ids for s in samples]),
        )


@dataclass(frozen=True)
class Window:
    """One model's probes in one pick window: a row of the output."""

    pick_lo: int
    pick_hi: int
    n_training: int
    n_validation: int
    colour_auc: float
    reward_r2: float
    pool_colour_r2: float


def bucket_row(ctx: np.ndarray, data: ProbeData, lo: int, hi: int) -> Window | None:
    """The three probes fitted and read in one pick window; None when it holds
    too few training or validation states."""
    m = (data.pick_abs >= lo) & (data.pick_abs <= hi)
    training, validation = m & ~data.is_validation, m & data.is_validation
    if training.sum() < MIN_TRAINING or validation.sum() < MIN_VALIDATION:
        return None
    aucs = [auc(data.y_col[validation, c],
                ridge_readout(ctx[training], data.y_col[training, c], ctx[validation]))
            for c in range(5)]
    r2_rew = weighted_r2(
        data.y_rew[validation],
        ridge_readout(ctx[training], data.y_rew[training], ctx[validation]))
    r2_pool = float(np.mean([
        weighted_r2(data.pool_frac[validation, c],
                    ridge_readout(ctx[training], data.pool_frac[training, c], ctx[validation]))
        for c in range(5)
    ]))
    return Window(lo, hi, int(training.sum()), int(validation.sum()), float(np.nanmean(aucs)),
                  r2_rew, r2_pool)


def model_rows(ctx: np.ndarray, data: ProbeData) -> list[Window]:
    """Every window's row for one model's CONTEXT vectors, standardised first."""
    ctx = (ctx - ctx.mean(0)) / (ctx.std(0) + 1e-6)
    rows = (bucket_row(ctx, data, lo, hi) for lo, hi in BUCKETS)
    return [row for row in rows if row is not None]


def print_model(gen: str, rows: list[Window]) -> None:
    print(f"\n=== {gen} — probes on the CONTEXT token ===")
    print(f"{'picks':>8s} {'n_validation':>12s} {'colour AUC':>11s} "
          f"{'reward R2':>10s} {'pool R2':>8s}")
    for r in rows:
        print(f"{r.pick_lo:3d}-{r.pick_hi:<4d} {r.n_validation:12d} "
              f"{r.colour_auc:11.3f} {r.reward_r2:10.3f} "
              f"{r.pool_colour_r2:8.3f}")


def run(args: argparse.Namespace) -> None:
    labels = args.labels.split(",")
    colours = ColourResolver(args.cards_path)
    targets = drafter_targets(args, colours)

    table = CardTable(args.cards_path)
    samples = [
        s for s in iter_corpus_states(args.corpus, table, dpl.StateFilter(
            labels=labels, limit_drafts=args.limit_drafts))
        if (s.draft_id, s.seat) in targets.final_colours
    ]
    print(f"{len(samples)} states, {len(targets.final_colours)} drafters")
    data = ProbeData.of(samples, targets, [colours(n) for n in table.names])

    results = {}
    for gen, runner in iter_runners(table, args.batch, dpl.agents(args, PROBED)):
        rows = model_rows(runner.conpooled_vectors(samples), data)
        print_model(gen, rows)
        results[gen] = [asdict(r) for r in rows]

    write_json(args.out_dir / OUTPUT,
               {"n_states": len(samples), "buckets": BUCKETS, "models": results})
    print(f"\nwrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
