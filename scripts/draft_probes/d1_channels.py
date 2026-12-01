"""D1 — the information audit: what each generation's policy actually reads.

Every channel of the state is disabled one at a time and the policy is re-run on
the *same* states. Three design rules, all forced by the critique:

- **Count-preserving edits.** Deleting a token block also changes how many tokens
  the trunk averages over, which moves every logit on its own. Each block is
  instead blanked by substituting the corpus-mean card vector for its cards, so
  only *which cards they are* is destroyed.
- **A size-matched placebo.** Blanking a big block moves the policy more than
  blanking a small one whatever it contains. Random subsets of non-PACK tokens
  of every size give the magnitude law, and each block is reported against the
  placebo of its own size.
- **All three generations on identical states.** gen-1 is distilled Forge, so a
  channel gen-1 already reads is Forge's and not the RL's.

Retype arms ask a different question: relabelling POOL as TAKEN keeps every card
and every count and destroys only the ownership distinction.

Each block's flip rate is then read against the placebo ladder interpolated at
the block's own mean size, inside each pack, because the blocks and the state
grow at very different rates across the draft: by pack 3 a seat holds about 37
cards it drafted, has passed about 32, and knows of about 143 taken by others.
That table is ``d1_placebo_table.csv``; ratio > 1 means the block carries more
than its size predicts.

Usage
-----
    python scripts/draft_probes/d1_channels.py --limit-drafts 150
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.csvio import write_csv
from _lib.jsonio import write_json
from _lib.markdown import print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import js_distance, softmax
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    CardTable,
    PickSample,
    argmaxes,
    iter_corpus_states,
    iter_runners,
    mean_substitute,
    payload_of,
    replay_fidelity,
    retype,
    set_context,
    zero_recency,
)

from draft.domain.draft_state import TYPE_PACK, TYPE_PASSED, TYPE_POOL, TYPE_TAKEN

BLOCKS = {"POOL": TYPE_POOL, "PASSED": TYPE_PASSED, "TAKEN": TYPE_TAKEN}


def placebo(k: int, mean_row: int, seed: int):
    """Blank ``k`` uniformly-chosen non-PACK tokens — the magnitude control."""
    rng = np.random.default_rng(seed)

    def apply(sample: PickSample):
        st = sample.state
        cand = np.flatnonzero(st.type_idx != TYPE_PACK)
        if cand.size == 0:
            return st
        take = rng.choice(cand, size=min(k, cand.size), replace=False)
        idx = st.card_idx.copy()
        idx[take] = mean_row
        return replace(st, card_idx=idx)

    return apply


def placebo_arms(ks, mean_row: int) -> list[tuple[str, object]]:
    """One placebo arm per size in ``ks``, each with a freshly seeded generator,
    so every model is run on the same random tokens."""
    return [(f"placebo k={k}", placebo(k, mean_row, seed=100 + k)) for k in ks]


def placebo_table(results: dict, mean_size: dict[int, dict[str, float]]) -> list[dict]:
    """Per model, pack and block: the block's flip rate against the placebo
    ladder's, interpolated at the block's mean size in that pack."""
    rows = []
    for gen, res in results.items():
        arms = {a["arm"]: a for a in res["arms"]}
        ks = sorted(int(a.split("=")[1]) for a in arms if a.startswith("placebo"))
        for pack in (1, 2, 3):
            curve_x = np.array([0.0] + [float(k) for k in ks])
            curve_y = np.array([0.0] + [arms[f"placebo k={k}"]["flip_by_pack"][pack]
                                        for k in ks])
            for block in BLOCKS:
                k = mean_size[pack][block]
                expected = float(np.interp(k, curve_x, curve_y))
                observed = arms[f"{block} identity"]["flip_by_pack"][pack]
                rows.append({
                    "model": gen, "pack": pack, "block": block,
                    "mean_size": round(k, 1),
                    "observed_flip": round(observed, 4),
                    "placebo_flip": round(expected, 4),
                    "ratio": round(observed / expected, 2) if expected > 0
                    else float("nan"),
                })
    return rows


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=150)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seat-label", default="gen4")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    models = dpl.agents(args)
    table = CardTable(args.cards_path)
    recorded = list(iter_corpus_states(args.corpus, table, dpl.StateFilter(
        labels=[args.seat_label], limit_drafts=args.limit_drafts)))
    mat = table.matrix()
    mean_row = table.add_vector(mat.mean(0), "<corpus-mean>")

    # Each sample carries one row holding its own POOL mean: the arm that keeps
    # the pool's average and destroys everything else about it.
    samples = []
    for s in recorded:
        sel = s.state.type_idx == TYPE_POOL
        vec = mat[s.state.card_idx[sel]].mean(0) if sel.any() else mat.mean(0)
        samples.append(s.carrying(table.add_vector(vec, "<pool-mean>")))

    block_size = {
        name: np.array([int((s.state.type_idx == tt).sum()) for s in samples])
        for name, tt in BLOCKS.items()
    }
    pack_no = np.array([s.state.pack_number for s in samples])
    pick_no = np.array([s.state.pick_number for s in samples])

    arms: list[tuple[str, object]] = [
        ("POOL identity", mean_substitute(TYPE_POOL, mean_row=mean_row)),
        ("POOL beyond its mean",
         mean_substitute(TYPE_POOL, mean_row=payload_of)),
        ("PASSED identity", mean_substitute(TYPE_PASSED, mean_row=mean_row)),
        ("TAKEN identity", mean_substitute(TYPE_TAKEN, mean_row=mean_row)),
        ("PASSED+TAKEN identity",
         mean_substitute(TYPE_PASSED, TYPE_TAKEN, mean_row=mean_row)),
        ("all context identity",
         mean_substitute(TYPE_POOL, TYPE_PASSED, TYPE_TAKEN, mean_row=mean_row)),
        ("ownership (POOL->TAKEN)", retype(TYPE_POOL, TYPE_TAKEN)),
        ("fate (TAKEN->PASSED)", retype(TYPE_TAKEN, TYPE_PASSED)),
        ("fate (PASSED->TAKEN)", retype(TYPE_PASSED, TYPE_TAKEN)),
        ("recency: PACK", zero_recency(TYPE_PACK)),
        ("recency: POOL", zero_recency(TYPE_POOL)),
        ("recency: PASSED+TAKEN", zero_recency(TYPE_PASSED, TYPE_TAKEN)),
        ("recency: all",
         zero_recency(TYPE_PACK, TYPE_POOL, TYPE_PASSED, TYPE_TAKEN)),
        ("pack_number -> 1", set_context(pack_number=1)),
        ("pick_number -> 1", set_context(pick_number=1)),
        ("pick_number -> 15", set_context(pick_number=15)),
    ]
    placebo_ks = [1, 2, 5, 10, 20, 40, 80, 160]

    results = {}
    for gen, runner in iter_runners(table, args.batch, models):
        base = runner.logits(samples)
        base_p = [softmax(ln) for ln in base]
        base_arg = argmaxes(base)
        fidelity = replay_fidelity(samples, base)

        rows = []
        for name, interv in arms + placebo_arms(placebo_ks, mean_row):
            alt = runner.logits(samples, interv)
            flip = np.array([int(np.argmax(a) != b)
                             for a, b in zip(alt, base_arg)])
            dist = np.array([js_distance(p, softmax(a)) for p, a in zip(base_p, alt)])
            row = {
                "arm": name,
                "flip": float(flip.mean()),
                "js": float(dist.mean()),
                "flip_by_pack": {int(p): float(flip[pack_no == p].mean())
                                 for p in (1, 2, 3)},
                "flip_pick_le8": float(flip[pick_no <= 8].mean()),
                "flip_pick_ge9": float(flip[pick_no >= 9].mean()),
            }
            if name in ("POOL identity", "PASSED identity", "TAKEN identity"):
                row["mean_block_size"] = float(
                    block_size[name.split()[0]].mean())
            rows.append(row)
        results[gen] = {
            "checkpoint": str(models[gen]),
            "n_states": len(samples),
            "replay_fidelity": fidelity,
            "arms": rows,
        }
        print(f"\n=== {gen}  n={len(samples)}  "
              f"self-replay fidelity {fidelity:.4f} ===")
        for r in rows:
            fb = r["flip_by_pack"]
            print(f"  {r['arm']:26s} flip {r['flip']:.4f}  JS {r['js']:.4f}"
                  f"  p1 {fb[1]:.3f} p2 {fb[2]:.3f} p3 {fb[3]:.3f}"
                  f"  <=8 {r['flip_pick_le8']:.3f} >=9 {r['flip_pick_ge9']:.3f}")

    mean_size = {int(p): {name: float(sizes[pack_no == p].mean())
                          for name, sizes in block_size.items()}
                 for p in sorted(set(pack_no.tolist()))}
    meta = {
        "corpus": str(args.corpus),
        "seat_label": args.seat_label,
        "limit_drafts": args.limit_drafts,
        "mean_block_size": {k: float(v.mean()) for k, v in block_size.items()},
        "mean_block_size_by_pack": mean_size,
        "placebo_ks": placebo_ks,
    }
    write_json(args.out_dir / "d1_channels.json", {"meta": meta, "models": results})
    print(f"\nmean block sizes: {meta['mean_block_size']}")
    print(f"wrote {args.out_dir / 'd1_channels.json'}")

    rows = placebo_table(results, mean_size)
    write_csv(args.out_dir / "d1_placebo_table.csv", rows)
    print("\nBlanking a block, against blanking the same number of random tokens.")
    print("ratio > 1: the block carries more than its size predicts.\n")
    for gen in results:
        print(f"=== {gen} ===")
        print_table(["pack", "block", "size", "observed", "placebo", "ratio"],
                    [[r["pack"], r["block"], f"{r['mean_size']:.1f}",
                      f"{r['observed_flip']:.3f}", f"{r['placebo_flip']:.3f}",
                      f"{r['ratio']:.2f}"] for r in rows if r["model"] == gen], "rlrrrr")
        print()
    print(f"wrote {args.out_dir / 'd1_placebo_table.csv'}")


if __name__ == "__main__":
    sys.exit(main())
