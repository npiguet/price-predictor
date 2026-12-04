"""D3 — state exchange: run every policy on every other policy's states.

Two confounds ruin a naive corpus comparison of drafting agents. **Supply**: an
agent with unusual colour taste is passed different packs, so its picks differ
without its judgement differing. **Self-selection**: the states an agent reaches
were produced by its own earlier picks, so "it looks good on its own drafts" can
be an artefact of the trajectory rather than of the pick. State exchange removes
both at once — evaluate policy A on the states policy B actually faced, paired
state by state.

Three parts, all inference-only over frozen checkpoints:

Part 1 — agreement matrix.
    For each seat label (``gen4``, ``gen1``, ``forge-full``) take that label's
    recorded pick states and run all three checkpoints on them. Report argmax
    agreement of each policy with the recorded pick and with each other policy,
    plus mean Jensen–Shannon distance between policies at temperature 1, broken
    down by pack number and by early (picks 1-8) vs late (9-15).
    Sanity: gen-4 on gen-4's own states must reproduce ~100 % of the recorded
    picks, and likewise gen-1 on gen-1's.

Part 2 — does gen-4 pick *better* on foreign states?
    On every seat label's states, compare the card each policy would take
    against the card actually taken. The foreign states, the ones gen-4 never
    produced, are those the ``forge-full`` and ``gen1`` seats faced (``FOREIGN``,
    listed in the output's meta); gen-4's own states are graded beside them.
    Two independent card-value graders:
      (a) ``shrunk_play_score`` from the sealed winnability labels. This is the
          encoder's own training target and the scorer's card values track it at
          Spearman 0.68, so agreement with it is partly circular.
      (b) Forge's bundled human draft rank (``draft_rank`` in the
          ``--forge-hints`` file), normalized position in a set's human pick
          order, **lower is better** — so the probe grades with
          ``-draft_rank``, making higher better for both graders. This one is
          exogenous to all three models and is the better grader.
    Deltas are paired per state; standard errors are clustered on ``draft_id``
    (a pod shares its card pool, so its picks move together).

Part 3 — leverage profile.
    Gen-3/gen-4 RL gave all 45 picks the same advantage and the same weight in
    the batch mean, but a pick's leverage on the final 23-card deck is
    concentrated early in each pack. On one fixed state set (gen-4's own), the
    per-(pack, pick) profile of KL(gen1 || gen4), KL(gen3 || gen4), the gen1/gen4
    argmax disagreement rate, and the mean pack size — the mechanical control,
    since a shrinking pack raises agreement on its own. Disagreement is reported
    raw and divided by the two-independent-uniform-draws baseline ``1 - 1/k``.

Usage
-----
    python scripts/draft_probes/d3_exchange.py --limit-drafts 200

``--batch 64`` is the default; drop it (16 works) when another job holds most of
the card's VRAM, or the driver's system-memory fallback turns the second forward
pass into a crawl without ever raising an OOM.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.corpora import card_column
from _lib.csvio import write_csv
from _lib.jsonio import write_json
from _lib.markdown import banner, num, print_table
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import cluster_mean_se, js_distance, kl_divergence, softmax, spearman
from draft_corpus_common import play_score
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    CardTable,
    PickSample,
    argmaxes,
    iter_corpus_states,
    iter_runners,
)

POLICIES = ("gen1", "gen3", "gen4")
SOURCES = ["gen4", "gen1", "forge-full"]
FOREIGN = ["forge-full", "gen1"]  # state sources gen-4 never produced
# What this script writes into --out-dir.
OUTPUT = "d3_exchange.json"
# Picks up to this one are a pack's early half; the late half is the rest.
EARLY_LAST_PICK = 8
# The slices part 1 reports, in column order.
SLICES = ("all", "pack1", "pack2", "pack3", "early(<=8)", "late(>=9)")
GRADERS = ("shrunk_play_score", "-draft_rank")
# The leverage metrics whose trend across the pick index the report prints.
TREND_KEYS = ("kl_gen1_gen4", "kl_gen3_gen4", "disagree_gen1_gen4", "disagree_over_baseline")


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    return kl_divergence(p, q, floor=1e-12)


def load_winnability_label_grader(path: Path) -> dict[str, float]:
    """name -> shrunk_play_score, dropping blank cells (no signal)."""
    if not path.exists():
        print(f"WARNING: missing {path}")
        return {}
    return play_score(path)


def load_rank_grader(path: Path) -> dict[str, float]:
    """name -> -draft_rank (Forge's human pick order; lower rank is better)."""
    if not path.exists():
        print(f"WARNING: missing {path}")
    return card_column(path, "draft_rank", -1.0)


@dataclass(frozen=True)
class Agreement:
    """Part 1: how often ``a`` picks what ``b`` picks (``b`` a policy or the
    recorded pick) on one source's states in one slice, and their mean JS
    distance (NaN against the recorded pick)."""

    state_source: str
    a: str
    b: str
    slice: str
    n: int
    agreement: float
    js: float


@dataclass(frozen=True)
class Grade:
    """Part 2: one policy's chosen card against the recorded one, by one grader,
    on one source's states."""

    state_source: str
    grader: str
    policy: str
    n: int
    mean_delta: float
    se_clustered: float
    t: float
    mean_grade_policy: float
    mean_grade_recorded: float
    agree_with_recorded: float
    frac_better: float
    frac_worse: float
    n_clusters: int


@dataclass(frozen=True)
class Leverage:
    """Part 3: how far the policies move apart at one ``(pack, pick)``."""

    pack: int
    pick: int
    n: int
    pack_size: float
    kl_gen1_gen4: float
    kl_gen3_gen4: float
    disagree_gen1_gen4: float
    disagree_gen3_gen4: float
    random_baseline: float
    disagree_over_baseline: float
    disagree_over_logk: float


# ------------------------------------------------------------------ the probe

def collect(corpus: Path, cards_path: Path, limit: int) -> tuple[CardTable, dict[str, list]]:
    table = CardTable(cards_path)
    buckets: dict[str, list] = {s: [] for s in SOURCES}
    for s in iter_corpus_states(corpus, table,
                                dpl.StateFilter(labels=SOURCES, limit_drafts=limit)):
        buckets[s.label].append(s)
    return table, buckets


def run_policies(table: CardTable, policies: dict[str, Path], buckets: dict[str, list],
                 batch: int) -> dict[str, dict[str, dict]]:
    """``runs[source][policy]``: per-sample softmax and argmax of every
    checkpoint on every source's states, each checkpoint loaded once.

    Every checkpoint must exist (part 3 compares all three on one state set),
    so a missing one stops the run before any loads rather than being skipped.
    """
    missing = [str(p) for p in policies.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing checkpoint {', '.join(missing)}")
    runs: dict[str, dict[str, dict]] = {src: {} for src in SOURCES if buckets[src]}
    for name, runner in iter_runners(table, batch, policies):
        for src in runs:
            logits = runner.logits(buckets[src])
            runs[src][name] = {"probs": [softmax(ln) for ln in logits],
                               "argmax": argmaxes(logits)}
            print(f"  {name} on '{src}' states done", flush=True)
    return runs


def slices(samples: list) -> dict[str, np.ndarray]:
    pack = np.array([s.state.pack_number for s in samples])
    pick = np.array([s.state.pick_number for s in samples])
    return {
        "all": np.ones(len(samples), dtype=bool),
        "pack1": pack == 1, "pack2": pack == 2, "pack3": pack == 3,
        "early(<=8)": pick <= EARLY_LAST_PICK, "late(>=9)": pick > EARLY_LAST_PICK,
    }


def _recorded_rows(src: str, samples: list, run: dict, sl: dict) -> list[Agreement]:
    """Each policy's argmax against the recorded pick, where one was embedded."""
    target = np.array([s.target for s in samples])
    valid = target >= 0
    rows = []
    for p in POLICIES:
        arg = run[p]["argmax"]
        for sname, mask in sl.items():
            m = mask & valid
            agreement = float((arg[m] == target[m]).mean()) if m.any() else float("nan")
            rows.append(Agreement(src, p, "recorded", sname, int(m.sum()), agreement,
                                  float("nan")))
    return rows


def _pair_rows(src: str, run: dict, sl: dict, pair: tuple[str, str]) -> list[Agreement]:
    """Two policies' argmax agreement and mean JS distance, per slice."""
    a, b = pair
    aa, ab = run[a]["argmax"], run[b]["argmax"]
    js = np.array([js_distance(x, y) for x, y in zip(run[a]["probs"], run[b]["probs"])])
    return [Agreement(src, a, b, sname, int(mask.sum()), float((aa[mask] == ab[mask]).mean()),
                      float(js[mask].mean()))
            for sname, mask in sl.items()]


def part1(buckets: dict[str, list], runs: dict[str, dict[str, dict]]) -> list[Agreement]:
    rows: list[Agreement] = []
    pairs = [(a, b) for i, a in enumerate(POLICIES) for b in POLICIES[i + 1:]]
    for src in runs:  # the sources with states, in SOURCES order
        sl = slices(buckets[src])
        rows += _recorded_rows(src, buckets[src], runs[src], sl)
        for pair in pairs:
            rows += _pair_rows(src, runs[src], sl, pair)
    return rows


def graded_states(samples: list[PickSample], run: dict, grade: dict[str, float]) -> list[int]:
    """The states where ``grade`` grades the recorded card and every policy's choice."""
    def graded(i: int, s: PickSample) -> bool:
        return (s.target >= 0 and s.taken_name in grade
                and all(s.pack_names[run[p]["argmax"][i]] in grade for p in POLICIES))

    return [i for i, s in enumerate(samples) if graded(i, s)]


@dataclass(frozen=True)
class GradedStates:
    """One source's states where one grader grades the recorded card and every
    policy's choice (``keep``, indices into ``samples``)."""

    src: str
    grader: str
    samples: list[PickSample]
    grade: dict[str, float]
    keep: list[int]

    def row(self, policy: str, arg: np.ndarray) -> Grade:
        """``policy``'s chosen card graded against the recorded one."""
        samples, keep = self.samples, self.keep
        clusters = [samples[i].draft_id for i in keep]
        rec = np.array([self.grade[samples[i].taken_name] for i in keep])
        pol = np.array([self.grade[samples[i].pack_names[arg[i]]] for i in keep])
        d = pol - rec
        same = np.array([arg[i] == samples[i].target for i in keep])
        _, se = cluster_mean_se(d, clusters)
        return Grade(self.src, self.grader, policy, len(keep), float(d.mean()), se,
                     float(d.mean() / se) if se > 0 else float("nan"),
                     float(pol.mean()), float(rec.mean()), float(same.mean()),
                     float((d > 0).mean()), float((d < 0).mean()), len(set(clusters)))


def part2(buckets: dict[str, list], runs: dict[str, dict[str, dict]],
          graders: dict[str, dict[str, float]]) -> list[Grade]:
    rows: list[Grade] = []
    active = {gname: grade for gname, grade in graders.items() if grade}
    for src in runs:  # the sources with states, in SOURCES order
        for gname, grade in active.items():
            keep = graded_states(buckets[src], runs[src], grade)
            graded = GradedStates(src, gname, buckets[src], grade, keep)
            if graded.keep:
                rows += [graded.row(p, runs[src][p]["argmax"]) for p in POLICIES]
    return rows


def _movement(samples: list, runs: dict[str, dict]) -> dict[str, np.ndarray]:
    """Per state: its pack size, and how far gen-1 and gen-3 sit from gen-4."""
    p1, p3, p4 = runs["gen1"]["probs"], runs["gen3"]["probs"], runs["gen4"]["probs"]
    return {
        "size": np.array([len(s.pack_names) for s in samples], dtype=float),
        "kl14": np.array([_kl(a, b) for a, b in zip(p1, p4)]),
        "kl34": np.array([_kl(a, b) for a, b in zip(p3, p4)]),
        "dis": (runs["gen1"]["argmax"] != runs["gen4"]["argmax"]).astype(float),
        "dis34": (runs["gen3"]["argmax"] != runs["gen4"]["argmax"]).astype(float),
    }


def _leverage_row(pk: int, pi: int, m: np.ndarray, move: dict[str, np.ndarray]) -> Leverage:
    k = float(move["size"][m].mean())
    dis = move["dis"][m].mean()
    # Both scales need more than one card to choose from; NaN divides to NaN.
    baseline, log_k = (1.0 - 1.0 / k, math.log(k)) if k > 1 else (float("nan"),) * 2
    return Leverage(
        pack=int(pk), pick=int(pi), n=int(m.sum()), pack_size=k,
        kl_gen1_gen4=float(move["kl14"][m].mean()),
        kl_gen3_gen4=float(move["kl34"][m].mean()),
        disagree_gen1_gen4=float(dis),
        disagree_gen3_gen4=float(move["dis34"][m].mean()),
        random_baseline=baseline,
        disagree_over_baseline=float(dis / baseline),
        disagree_over_logk=float(dis / log_k),
    )


def part3(samples: list, runs: dict[str, dict]) -> list[Leverage]:
    """Per-(pack, pick) policy movement on ONE fixed state set."""
    pack = np.array([s.state.pack_number for s in samples])
    pick = np.array([s.state.pick_number for s in samples])
    move = _movement(samples, runs)
    cells = [(pk, pi) for pk in sorted(set(pack.tolist())) for pi in sorted(set(pick.tolist()))]
    masks = (((pk, pi), (pack == pk) & (pick == pi)) for pk, pi in cells)
    return [_leverage_row(pk, pi, m, move) for (pk, pi), m in masks if m.any()]


def per_pick(lev: list[Leverage], key: str) -> list[tuple[int, float]]:
    """One leverage metric at each pick within the pack: its mean over the
    packs, weighted by their state counts, NaN cells left out (a pick where
    every cell is NaN is left out too)."""
    by_pick: dict[int, list] = {}
    for r in lev:
        by_pick.setdefault(r.pick, []).append((r.n, getattr(r, key)))
    ok = []
    for pick in sorted(by_pick):
        ws = [(n, v) for n, v in by_pick[pick] if v == v]
        if ws:
            ok.append((pick, sum(n * v for n, v in ws) / sum(n for n, _ in ws)))
    return ok


def pick_trend(lev: list[Leverage], key: str) -> list:
    """One leverage metric across the pick index: its mean over the early and
    the late picks, and its Spearman with the pick."""
    ok = per_pick(lev, key)
    rho = (spearman(np.array([p for p, _ in ok]), np.array([v for _, v in ok]))
           if len(ok) > 2 else float("nan"))
    return [key, num(np.mean([v for p, v in ok if p <= EARLY_LAST_PICK])),
            num(np.mean([v for p, v in ok if p > EARLY_LAST_PICK])), f"{rho:+.3f}"]


# --------------------------------------------------------------------- report

def _print_agreement(agree: list[Agreement]) -> None:
    banner("PART 1 - agreement matrix (state exchange)")
    for src in SOURCES:
        rs = [r for r in agree if r.state_source == src]
        if not rs:
            continue
        n = next((r.n for r in rs if r.slice == "all"), 0)
        print(f"\nstates from seat label '{src}'   n={n}")
        print_table(["pair", "all", "pack1", "pack2", "pack3", "early", "late", "JS(all)"],
                    _agreement_rows(rs), "l" + "r" * 7)


def _agreement_rows(rs: list[Agreement]) -> list[list]:
    """One table row per pair of one source's rows, its slices as columns."""
    rows = []
    for key in dict.fromkeys((r.a, r.b) for r in rs):
        by = {x.slice: x for x in rs if (x.a, x.b) == key}
        rows.append([f"{key[0]} vs {key[1]}"]
                    + [num(by[c].agreement) for c in SLICES] + [num(by["all"].js)])
    return rows


def _print_grades(grades: list[Grade]) -> None:
    banner("PART 2 - grade of the policy's card minus grade of the card taken\n"
           "        (paired per state; SE clustered on draft_id; higher = better)")
    for gname in GRADERS:
        rs = [r for r in grades if r.grader == gname]
        if not rs:
            continue
        print(f"\ngrader: {gname}")
        print_table(["states", "policy", "n", "dmean", "SE", "t", "agree", "better", "worse"],
                    [[r.state_source, r.policy, r.n, num(r.mean_delta, 5),
                      num(r.se_clustered, 5), num(r.t, 2),
                      num(r.agree_with_recorded, 3), num(r.frac_better, 3),
                      num(r.frac_worse, 3)] for r in rs], "llrrrrrrr")


def _print_leverage(lev: list[Leverage]) -> None:
    banner("PART 3 - leverage profile on gen-4's own states")
    print_table(["pack", "pick", "n", "|pack|", "KL(1||4)", "KL(3||4)", "dis14", "dis34",
                 "rand", "dis/rand"],
                [[r.pack, r.pick, r.n, num(r.pack_size, 2),
                  num(r.kl_gen1_gen4), num(r.kl_gen3_gen4),
                  num(r.disagree_gen1_gen4, 3), num(r.disagree_gen3_gen4, 3),
                  num(r.random_baseline), num(r.disagree_over_baseline)]
                 for r in lev], "r" * 10)
    print("\ntrend across pick index (mean over packs, weighted by n):")
    print_table(["metric", "picks 1-8", "picks 9-15", "spearman(pick, value)"],
                [pick_trend(lev, key) for key in TREND_KEYS], "lrrr")


def report(agree, grades, lev, meta) -> None:
    _print_agreement(agree)
    _print_grades(grades)
    _print_leverage(lev)
    print(f"\ngrader coverage: winnability-label {meta['n_winnability_label_cards']} cards, "
          f"draft_rank {meta['n_rank_cards']} cards")


def main() -> int | None:
    ap = argparse.ArgumentParser(description=__doc__)
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap, POLICIES)
    dpl.add_winnability_labels_argument(ap)
    dpl.add_forge_hints_argument(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


def write_outputs(out_dir: Path, meta: dict, tables: dict[str, list]) -> None:
    """The JSON holding the meta and every table, and one CSV per non-empty table."""
    rows = {name: [asdict(r) for r in table] for name, table in tables.items()}
    write_json(out_dir / OUTPUT, {"meta": meta, **rows})
    for name in (name for name, table in rows.items() if table):
        write_csv(out_dir / f"d3_{name}.csv", rows[name])


def run(args: argparse.Namespace) -> None:
    policies = dpl.agents(args, POLICIES)
    print(f"corpus {args.corpus}")
    table, buckets = collect(args.corpus, args.cards_path, args.limit_drafts)
    for s in SOURCES:
        print(f"  states[{s}] = {len(buckets[s])}")

    runs = run_policies(table, policies, buckets, args.batch)

    graders = dict(zip(GRADERS, (load_winnability_label_grader(args.winnability_labels),
                                 load_rank_grader(args.forge_hints))))
    meta = {
        "corpus": str(args.corpus),
        "limit_drafts": args.limit_drafts,
        "checkpoints": {n: str(p) for n, p in policies.items()},
        "n_states": {s: len(buckets[s]) for s in SOURCES},
        "n_winnability_label_cards": len(graders["shrunk_play_score"]),
        "n_rank_cards": len(graders["-draft_rank"]),
        "foreign_sources": FOREIGN,
    }

    agree = part1(buckets, runs)
    grades = part2(buckets, runs, graders)
    lev = part3(buckets["gen4"], runs["gen4"])
    write_outputs(args.out_dir, meta, {"agreement": agree, "grades": grades, "leverage": lev})
    report(agree, grades, lev, meta)
    print(f"\nwrote {args.out_dir / OUTPUT} and d3_*.csv")


if __name__ == "__main__":
    sys.exit(main())
