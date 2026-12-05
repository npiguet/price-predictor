"""D1 — the information audit: what each generation's policy actually reads.

Every channel of the state is disabled one at a time and the policy is re-run on
the *same* states. Three design rules, all forced by the critique:

- **Count-preserving edits.** Deleting a token block also changes how many tokens
  the trunk averages over, which moves every logit on its own. Each block is
  instead blanked by substituting the corpus-mean card embedding for its cards, so
  only *which cards they are* is destroyed.
- **A size-matched placebo.** Blanking a big block moves the policy more than
  blanking a small one whatever it contains. Random subsets of non-PACK tokens
  of every size give the magnitude law, and each block is reported against the
  placebo of its own size.
- **Every agent on identical states and identical edits.** gen-1 is distilled
  Forge, so a channel gen-1 already reads is Forge's and not the RL's.

Retype arms ask a different question: relabelling POOL as TAKEN keeps every card
and every count and destroys only the ownership distinction.

Each block's flip rate is then read against the placebo ladder interpolated at
the block's own mean size, inside each pack, because the blocks and the state
grow at very different rates across the draft: in the record's run, by pack 3 a
drafter holds about 37 cards it drafted, has passed about 32, and knows of about
143 taken by others. That table is ``d1_placebo_table.csv``; ratio > 1 means the
block carries more than its size predicts.

Usage
-----
    python scripts/draft_probes/d1_channels.py --limit-drafts 150
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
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
    Intervention,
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

# What this script writes into --out-dir.
OUTPUT = "d1_channels.json"
PLACEBO_TABLE = "d1_placebo_table.csv"
# The blocks blanked one at a time, in the order the placebo table lists them.
BLOCKS = {"POOL": TYPE_POOL, "PASSED": TYPE_PASSED, "TAKEN": TYPE_TAKEN}
# The arm blanking each block alone; its row also reports the block's mean size.
IDENTITY_ARM = {block: f"{block} identity" for block in BLOCKS}
PACKS = (1, 2, 3)
# Picks up to this one are a pack's early half; the late half is the rest.
EARLY_LAST_PICK = 8
# The placebo ladder: how many random non-PACK tokens each placebo arm blanks.
PLACEBO_KS = (1, 2, 5, 10, 20, 40, 80, 160)


def placebo(k: int, mean_row: int, seed: int) -> Intervention:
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


def placebo_arms(mean_row: int) -> list[tuple[str, Intervention]]:
    """One placebo arm per size in ``PLACEBO_KS``, each with a freshly seeded
    generator, so every model is run on the same random tokens."""
    return [(f"placebo k={k}", placebo(k, mean_row, seed=100 + k)) for k in PLACEBO_KS]


def _blank(*types: int) -> Callable[[int], Intervention]:
    """An arm substituting the corpus-mean row for the cards of ``types``."""
    return lambda mean_row: mean_substitute(*types, mean_row=mean_row)


def _always(intervention: Intervention) -> Callable[[int], Intervention]:
    """An arm that does not read the corpus-mean row."""
    return lambda _mean_row: intervention


# Every arm but the placebo ladder, in report order: its name, and how to build
# it from the corpus-mean row.
ARMS = (
    (IDENTITY_ARM["POOL"], _blank(TYPE_POOL)),
    # Each sample carries the row of its own POOL mean: the arm keeps the pool's
    # average and destroys everything else about it.
    ("POOL beyond its mean", _always(mean_substitute(TYPE_POOL, mean_row=payload_of))),
    (IDENTITY_ARM["PASSED"], _blank(TYPE_PASSED)),
    (IDENTITY_ARM["TAKEN"], _blank(TYPE_TAKEN)),
    ("PASSED+TAKEN identity", _blank(TYPE_PASSED, TYPE_TAKEN)),
    ("all context identity", _blank(TYPE_POOL, TYPE_PASSED, TYPE_TAKEN)),
    ("ownership (POOL->TAKEN)", _always(retype(TYPE_POOL, TYPE_TAKEN))),
    ("fate (TAKEN->PASSED)", _always(retype(TYPE_TAKEN, TYPE_PASSED))),
    ("fate (PASSED->TAKEN)", _always(retype(TYPE_PASSED, TYPE_TAKEN))),
    ("recency: PACK", _always(zero_recency(TYPE_PACK))),
    ("recency: POOL", _always(zero_recency(TYPE_POOL))),
    ("recency: PASSED+TAKEN", _always(zero_recency(TYPE_PASSED, TYPE_TAKEN))),
    ("recency: all", _always(zero_recency(TYPE_PACK, TYPE_POOL, TYPE_PASSED, TYPE_TAKEN))),
    ("pack_number -> 1", _always(set_context(pack_number=1))),
    ("pick_number -> 1", _always(set_context(pick_number=1))),
    ("pick_number -> 15", _always(set_context(pick_number=15))),
)


def arms(mean_row: int) -> list[tuple[str, Intervention]]:
    """Every arm of one model's run, the placebo ladder last."""
    return [(name, build(mean_row)) for name, build in ARMS] + placebo_arms(mean_row)


@dataclass(frozen=True)
class States:
    """The replayed states every model is run on, with their clock and block sizes."""

    samples: list[PickSample]
    mean_row: int
    pack_no: np.ndarray
    pick_no: np.ndarray
    block_size: dict[str, np.ndarray]

    @classmethod
    def of(cls, samples: list[PickSample], mean_row: int) -> States:
        return cls(
            samples, mean_row,
            np.array([s.state.pack_number for s in samples]),
            np.array([s.state.pick_number for s in samples]),
            {name: np.array([int((s.state.type_idx == tt).sum()) for s in samples])
             for name, tt in BLOCKS.items()},
        )

    def mean_size_by_pack(self) -> dict[int, dict[str, float]]:
        return {int(p): {name: float(sizes[self.pack_no == p].mean())
                         for name, sizes in self.block_size.items()}
                for p in sorted(set(self.pack_no.tolist()))}


def replayed_states(args: argparse.Namespace, table: CardTable) -> States:
    """The agent name's recorded picks, each carrying the row of its POOL mean,
    with the corpus-mean row staged before them."""
    recorded = list(iter_corpus_states(args.corpus, table, dpl.StateFilter(
        labels=[args.agent_name], limit_drafts=args.limit_drafts)))
    mat = table.matrix()
    mean_row = table.add_vector(mat.mean(0), "<corpus-mean>")
    samples = []
    for s in recorded:
        sel = s.state.type_idx == TYPE_POOL
        vec = mat[s.state.card_idx[sel]].mean(0) if sel.any() else mat.mean(0)
        samples.append(s.carrying(table.add_vector(vec, "<pool-mean>")))
    return States.of(samples, mean_row)


@dataclass(frozen=True)
class Baseline:
    """One model's unedited policy on the states: its distributions and picks."""

    probs: list[np.ndarray]
    argmax: np.ndarray


def arm_row(name: str, alt, base: Baseline, states: States) -> dict:
    """How far one arm moves the policy from its unedited picks."""
    flip = np.array([int(np.argmax(a) != b) for a, b in zip(alt, base.argmax)])
    dist = np.array([js_distance(p, softmax(a)) for p, a in zip(base.probs, alt)])
    row = {
        "arm": name,
        "flip": float(flip.mean()),
        "js": float(dist.mean()),
        "flip_by_pack": {p: float(flip[states.pack_no == p].mean()) for p in PACKS},
        "flip_pick_le8": float(flip[states.pick_no <= EARLY_LAST_PICK].mean()),
        "flip_pick_ge9": float(flip[states.pick_no > EARLY_LAST_PICK].mean()),
    }
    block = next((b for b, arm in IDENTITY_ARM.items() if arm == name), None)
    if block is not None:
        row["mean_block_size"] = float(states.block_size[block].mean())
    return row


def measure(runner, states: States) -> tuple[float, list[dict]]:
    """One model's self-replay fidelity, and one row per arm."""
    logits = runner.logits(states.samples)
    base = Baseline([softmax(ln) for ln in logits], argmaxes(logits))
    rows = [arm_row(name, runner.logits(states.samples, interv), base, states)
            for name, interv in arms(states.mean_row)]
    return replay_fidelity(states.samples, logits), rows


def print_model(gen: str, n_states: int, fidelity: float, rows: list[dict]) -> None:
    print(f"\n=== {gen}  n={n_states}  "
          f"self-replay fidelity {fidelity:.4f} ===")
    for r in rows:
        fb = r["flip_by_pack"]
        print(f"  {r['arm']:26s} flip {r['flip']:.4f}  JS {r['js']:.4f}"
              f"  p1 {fb[1]:.3f} p2 {fb[2]:.3f} p3 {fb[3]:.3f}"
              f"  <=8 {r['flip_pick_le8']:.3f} >=9 {r['flip_pick_ge9']:.3f}")


def _placebo_curve(arms_by_name: dict, pack: int) -> tuple[np.ndarray, np.ndarray]:
    """The placebo ladder's flip rate in ``pack`` against its size, from 0 at 0."""
    ks = sorted(int(a.split("=")[1]) for a in arms_by_name if a.startswith("placebo"))
    return (np.array([0.0] + [float(k) for k in ks]),
            np.array([0.0] + [arms_by_name[f"placebo k={k}"]["flip_by_pack"][pack] for k in ks]))


def placebo_table(results: dict, mean_size: dict[int, dict[str, float]]) -> list[dict]:
    """Per model, pack and block: the block's flip rate against the placebo
    ladder's, interpolated at the block's mean size in that pack."""
    rows = []
    for gen, res in results.items():
        arms_by_name = {a["arm"]: a for a in res["arms"]}
        for pack in PACKS:
            rows.extend(_pack_rows(gen, pack, arms_by_name, mean_size[pack]))
    return rows


def _pack_rows(gen: str, pack: int, arms_by_name: dict, sizes: dict[str, float]) -> list[dict]:
    """One model's placebo-table rows for one pack, one per block."""
    curve_x, curve_y = _placebo_curve(arms_by_name, pack)
    rows = []
    for block in BLOCKS:
        k = sizes[block]
        expected = float(np.interp(k, curve_x, curve_y))
        observed = arms_by_name[IDENTITY_ARM[block]]["flip_by_pack"][pack]
        rows.append({
            "model": gen, "pack": pack, "block": block,
            "mean_size": round(k, 1),
            "observed_flip": round(observed, 4),
            "placebo_flip": round(expected, 4),
            "ratio": round(observed / expected, 2) if expected > 0 else float("nan"),
        })
    return rows


def print_placebo_table(rows: list[dict], gens) -> None:
    print("\nBlanking a block, against blanking the same number of random tokens.")
    print("ratio > 1: the block carries more than its size predicts.\n")
    for gen in gens:
        print(f"=== {gen} ===")
        print_table(["pack", "block", "size", "observed", "placebo", "ratio"],
                    [[r["pack"], r["block"], f"{r['mean_size']:.1f}",
                      f"{r['observed_flip']:.3f}", f"{r['placebo_flip']:.3f}",
                      f"{r['ratio']:.2f}"] for r in rows if r["model"] == gen], "rlrrrr")
        print()


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=150)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--agent-name", default="gen4")
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def run(args: argparse.Namespace) -> None:
    models = dpl.agents(args)
    table = CardTable(args.cards_path)
    states = replayed_states(args, table)
    n_states = len(states.samples)

    results = {}
    for gen, runner in iter_runners(table, args.batch, models):
        fidelity, rows = measure(runner, states)
        results[gen] = {"checkpoint": str(models[gen]), "n_states": n_states,
                        "replay_fidelity": fidelity, "arms": rows}
        print_model(gen, n_states, fidelity, rows)

    mean_size = states.mean_size_by_pack()
    meta = {
        "corpus": str(args.corpus),
        "agent_name": args.agent_name,
        "limit_drafts": args.limit_drafts,
        "mean_block_size": {k: float(v.mean()) for k, v in states.block_size.items()},
        "mean_block_size_by_pack": mean_size,
        "placebo_ks": list(PLACEBO_KS),
    }
    write_json(args.out_dir / OUTPUT, {"meta": meta, "models": results})
    print(f"\nmean block sizes: {meta['mean_block_size']}")
    print(f"wrote {args.out_dir / OUTPUT}")

    rows = placebo_table(results, mean_size)
    write_csv(args.out_dir / PLACEBO_TABLE, rows)
    print_placebo_table(rows, results)
    print(f"wrote {args.out_dir / PLACEBO_TABLE}")


if __name__ == "__main__":
    sys.exit(main())
