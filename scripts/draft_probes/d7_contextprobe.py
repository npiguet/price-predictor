"""D7 — what the CONTEXT token knows, and when it knows it.

An auxiliary head fitted to a token the deployed policy never reads. The trunk
puts one ``CONTEXT`` token in front of the cards; the policy head reads only the
``PACK`` positions, and gen-3/gen-4 carry the critic head untrained. So the
CONTEXT token's output is a summary the agent computes and then discards, which
makes it the honest place to ask what the model has worked out about the draft.

Three targets, fitted by ridge on a draft-disjoint split and read off pick by
pick:

- **the seat's eventual two colours** — five one-vs-rest ridge probes, scored by
  AUC. Asks when commitment is represented, and whether it is represented before
  the pool itself reveals it.
- **the seat's final pod-relative `deck_score`** — the exact quantity GRPO
  optimised, and the one the untrained critic head would have carried. A trunk
  that predicts it has learned a value function without a value head.
- **the pool's current colour fractions** — the control. The model can read this
  straight off its own POOL tokens, so it bounds what "the probe can decode X"
  is worth.

Usage
-----
    python scripts/draft_probes/d7_contextprobe.py --limit-drafts 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import auc, weighted_r2
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    WUBRG,
    CardTable,
    absolute_pick,
    deck_lane,
    iter_corpus_records,
    iter_corpus_states,
    iter_runners,
    pool_colour_fraction,
)

from draft.application.draft_training_common import leave_one_out_rewards

PROBED = ("gen1", "gen3", "gen4")
RIDGE_ALPHA = 30.0


def ridge_readout(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    """A ridge fit on the train rows, read off the validation rows."""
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


def run(args: argparse.Namespace) -> None:
    labels = args.labels.split(",")
    colours = ColourResolver(args.cards_path)

    # Per-seat targets: eventual colours, and the pod-relative reward.
    final_colours: dict[tuple[str, int], np.ndarray] = {}
    reward: dict[tuple[str, int], float] = {}
    for rec in iter_corpus_records(args.corpus, args.limit_drafts):
        loo = leave_one_out_rewards(rec)
        for i, seat in enumerate(rec.seats):
            if not seat.deck or seat.deck_score is None:
                continue
            top = deck_lane(seat.deck, colours)
            final_colours[(rec.draft_id, i)] = np.array(
                [1.0 if c in top else 0.0 for c in WUBRG], dtype=np.float32)
            reward[(rec.draft_id, i)] = loo[i]

    table = CardTable(args.cards_path)
    samples = [
        s for s in iter_corpus_states(
            args.corpus, table, labels=labels, limit_drafts=args.limit_drafts)
        if (s.draft_id, s.seat) in final_colours
    ]
    print(f"{len(samples)} states, {len(final_colours)} seats")

    table.matrix()
    colour_of_row = [colours(n) for n in table.names]
    pool_frac = np.array([pool_colour_fraction(s.state, colour_of_row) for s in samples],
                         dtype=np.float32)

    y_col = np.stack([final_colours[(s.draft_id, s.seat)] for s in samples])
    y_rew = np.array([reward[(s.draft_id, s.seat)] for s in samples],
                     dtype=np.float32)
    pick_abs = np.array([absolute_pick(s.state) for s in samples])
    draft_ids = sorted({s.draft_id for s in samples})
    val_ids = set(draft_ids[::4])            # draft-disjoint 25 % validation
    is_val = np.array([s.draft_id in val_ids for s in samples])

    buckets = [(1, 5), (6, 10), (11, 15), (16, 22), (23, 30), (31, 38), (39, 45)]
    results = {}
    for gen, runner in iter_runners(table, args.batch, dpl.agents(args, PROBED)):
        ctx = runner.context_vectors(samples)
        ctx = (ctx - ctx.mean(0)) / (ctx.std(0) + 1e-6)
        rows = []
        for lo, hi in buckets:
            m = (pick_abs >= lo) & (pick_abs <= hi)
            tr, va = m & ~is_val, m & is_val
            if tr.sum() < 200 or va.sum() < 100:
                continue
            aucs = [auc(y_col[va, c], ridge_readout(ctx[tr], y_col[tr, c], ctx[va]))
                    for c in range(5)]
            r2_rew = weighted_r2(y_rew[va], ridge_readout(ctx[tr], y_rew[tr], ctx[va]))
            r2_pool = float(np.mean([
                weighted_r2(pool_frac[va, c], ridge_readout(ctx[tr], pool_frac[tr, c], ctx[va]))
                for c in range(5)
            ]))
            rows.append({
                "pick_lo": lo, "pick_hi": hi, "n_train": int(tr.sum()),
                "n_val": int(va.sum()),
                "colour_auc": float(np.nanmean(aucs)),
                "reward_r2": r2_rew,
                "pool_colour_r2": r2_pool,
            })
        results[gen] = rows
        print(f"\n=== {gen} — probes on the CONTEXT token ===")
        print(f"{'picks':>8s} {'n_val':>7s} {'colour AUC':>11s} "
              f"{'reward R2':>10s} {'pool R2':>8s}")
        for r in rows:
            print(f"{r['pick_lo']:3d}-{r['pick_hi']:<4d} {r['n_val']:7d} "
                  f"{r['colour_auc']:11.3f} {r['reward_r2']:10.3f} "
                  f"{r['pool_colour_r2']:8.3f}")

    (args.out_dir / "d7_contextprobe.json").write_text(
        json.dumps({"n_states": len(samples), "buckets": buckets,
                    "models": results}, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out_dir / 'd7_contextprobe.json'}")


if __name__ == "__main__":
    sys.exit(main())
