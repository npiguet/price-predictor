"""D9 — which measured habits track strength, and which track training length?

Every gen-4 run drifts at a near-constant rate whether or not its rounds carried
signal (`d5_corpus.py`, analysis 3). So a habit that grows monotonically across
the generations might be what made the agent stronger, or might be what a
fixed-step walk away from the starting checkpoint produces on its own. The two readings
have the same shape and different consequences, and nothing in the study so far
separates them.

Six checkpoints carry two known axes: their yardstick margin over gen-1, and the
cumulative number of learner picks that produced them. Computing the same metric
on all six and reading it against both axes says which axis it follows.

The four gen-4 siblings alone cannot answer this — their yardstick order and
their training-length order are identical, so the two axes are collinear across
them. What breaks the tie is one pair. `t2all_decay0.3` trained on about two and
a half times the picks of `t2all_nodecay` and finished level with it on the
yardstick, well inside the error bars. A metric that moves between those two
is following training length; a metric that does not is following strength.

Metrics, all computed on identical inputs across the six models:

- the spread of the context-free pack-1-pick-1 card ranking;
- the white-and-green over blue-and-red colour lean in that ranking;
- its rank correlation with Forge's human pick order and with the scorer's card
  values;
- the share of all picks the context-free ranking already decides;
- the policy movement when the `POOL` and `TAKEN` card identities are blanked,
  which is architectural and should follow neither axis.

Usage
-----
    python scripts/draft_probes/d9_signatures.py --limit-drafts 150
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.corpora import card_column
from _lib.jsonio import write_json
from _lib.probe_run import add_out_dir_argument, run_probe
from _lib.stats import spearman
from draft_corpus_common import ColourResolver
from draft_probes import probe_lib as dpl
from draft_probes.probe_lib import (
    CardTable,
    PickSample,
    argmaxes,
    card_scalars,
    centred,
    iter_corpus_states,
    iter_runners,
    mean_substitute,
    p1p1_samples,
    static_agreement,
)

from draft.domain.draft_state import TYPE_POOL, TYPE_TAKEN


@dataclass(frozen=True)
class Subject:
    """One checkpoint d9 reads: the agent flag naming it, its yardstick margin
    over gen-1, and the cumulative learner picks that produced it."""

    agent: str
    margin: float
    picks: int


# Margins and per-generation pick counts are from
# experiments/2026-08-09-draft-agent-gen4-online-grpo.md; gen-3's ~110k picks are
# the shared starting checkpoint every gen-4 candidate inherits.
SUBJECTS = {
    "gen1": Subject("gen1", 0.000, 0),
    "gen3": Subject("gen3", 0.824, 110_000),
    "t3all": Subject("t3all", 1.152, 185_000),
    "t3learner": Subject("t3learner", 1.276, 200_000),
    "t2nodecay": Subject("gen4b", 1.328, 205_000),
    "t2decay": Subject("gen4", 1.380, 515_000),
}
AGENTS = ("gen1", "gen3", "t3all", "t3learner", "gen4b", "gen4")
# The pair that breaks the tie between the two axes: level on the yardstick,
# about 2.5x apart in training length.
SHORT, LONG = "t2nodecay", "t2decay"
WG, UR = frozenset("WG"), frozenset("UR")
# The metrics computed on every checkpoint, in report order.
METRICS = ("p1p1_sd", "colour_lean", "rho_human", "rho_vswap",
           "context_free", "pool_flip", "taken_flip")
# What this script writes into --out-dir.
OUTPUT = "d9_signatures.json"


def pair_cell(value: float | None, width: int) -> str:
    """One model of the t2 pair in the summary table; n/a when its checkpoint
    was missing and the model was skipped."""
    return f"{'n/a':>{width}s}" if value is None else f"{value:{width}.3f}"


def main() -> int | None:
    ap = argparse.ArgumentParser()
    dpl.add_corpus_arguments(ap)
    dpl.add_agent_arguments(ap, AGENTS)
    dpl.add_forge_hints_argument(ap)
    dpl.add_card_values_argument(ap)
    add_out_dir_argument(ap)
    ap.add_argument("--limit-drafts", type=int, default=500)
    ap.add_argument("--state-drafts", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min-appearances", type=int, default=5)
    args = ap.parse_args()
    return run_probe(args, lambda: run(args), __file__)


@dataclass(frozen=True)
class Inputs:
    """What every checkpoint is measured on: the opening boosters, the full
    gen-4 states, the corpus-mean card row, and the two graders."""

    p1p1: list[PickSample]
    states: list[PickSample]
    mean_row: int
    colours: ColourResolver
    human: dict[str, float]
    vswap: dict[str, float]
    min_appearances: int


def read_inputs(args: argparse.Namespace, table: CardTable) -> Inputs:
    colours = ColourResolver(args.cards_path)
    # Forge's draft rank is "lower is picked earlier", so flip it to make every
    # grader point the same way.
    human = card_column(args.forge_hints, "draft_rank", -1.0)
    vswap = card_column(args.card_values, "v_swap")
    print(f"graders: human {len(human)}, v_swap {len(vswap)}")

    p1p1 = p1p1_samples(args.corpus, table, args.limit_drafts)
    states = list(iter_corpus_states(args.corpus, table, dpl.StateFilter(
        labels=["gen4"], limit_drafts=args.state_drafts)))
    print(f"{len(p1p1)} opening boosters, {len(states)} full states")

    mean_row = table.add_vector(table.matrix().mean(0), "<corpus-mean>")
    return Inputs(p1p1, states, mean_row, colours, human, vswap, args.min_appearances)


def colour_lean(scalar: dict[str, float], colours: ColourResolver) -> float:
    """Mean scalar of the white/green cards minus that of the blue/red ones."""
    lean_wg = [v for k, v in scalar.items() if colours(k) and colours(k) <= WG]
    lean_ur = [v for k, v in scalar.items() if colours(k) and colours(k) <= UR]
    return float(np.mean(lean_wg) - np.mean(lean_ur))


def rho(scalar: dict[str, float], grader: dict[str, float]) -> float:
    """Spearman of the scalar against a grader over the cards both cover."""
    common = [k for k in scalar if k in grader]
    return spearman(np.array([scalar[k] for k in common]),
                    np.array([grader[k] for k in common]))


def context_free(states: list[PickSample], scalar: dict[str, float], base_arg) -> float:
    """How often the context-free ranking already decides the real pick, over
    the picks that are a choice at all."""
    agree = static_agreement(states, scalar, base_arg)
    decided = agree[np.isfinite(agree) & (np.array([len(s.pack_names) for s in states]) >= 2)]
    return float(decided.mean()) if decided.size else float("nan")


def flip_rate(runner, states: list[PickSample], intervention, base_arg) -> float:
    """Share of the states whose argmax pick the intervention changes."""
    alt = runner.logits(states, intervention)
    return float(np.mean([int(np.argmax(a) != b) for a, b in zip(alt, base_arg)]))


def checkpoint_row(name: str, runner, inputs: Inputs) -> dict:
    """Every metric of one checkpoint, with its two axes."""
    subject = SUBJECTS[name]
    # Context-free card scalar: centre each booster, then average per card.
    scalar, appear = card_scalars(inputs.p1p1, centred(runner.logits(inputs.p1p1)))
    scalar = {k: v for k, v in scalar.items() if appear[k] >= inputs.min_appearances}
    base_arg = argmaxes(runner.logits(inputs.states))
    return {
        "model": name, "margin": subject.margin, "picks": subject.picks,
        "p1p1_sd": float(np.array(list(scalar.values())).std()),
        "colour_lean": colour_lean(scalar, inputs.colours),
        "rho_human": rho(scalar, inputs.human),
        "rho_vswap": rho(scalar, inputs.vswap),
        "context_free": context_free(inputs.states, scalar, base_arg),
        "pool_flip": flip_rate(runner, inputs.states,
                               mean_substitute(TYPE_POOL, mean_row=inputs.mean_row), base_arg),
        "taken_flip": flip_rate(runner, inputs.states,
                                mean_substitute(TYPE_TAKEN, mean_row=inputs.mean_row), base_arg),
        "n_cards": len(scalar),
    }


@dataclass(frozen=True)
class Axes:
    """The two known axes over the checkpoints that ran: yardstick margin and
    log10 of the cumulative learner picks."""

    margin: np.ndarray
    log_picks: np.ndarray

    @classmethod
    def of(cls, rows: list[dict]) -> Axes:
        return cls(np.array([r["margin"] for r in rows]),
                   np.log10(np.array([r["picks"] for r in rows], dtype=float) + 1.0))

    def correlation(self) -> float:
        return float(np.corrcoef(self.margin, self.log_picks)[0, 1])


def _pair_gap(by_name: dict[str, dict], metric: str) -> float:
    """The long minus the short t2 run on ``metric``; NaN when either was skipped."""
    if SHORT in by_name and LONG in by_name:
        return by_name[LONG][metric] - by_name[SHORT][metric]
    return float("nan")


def metric_summary(metric: str, rows: list[dict], axes: Axes) -> dict:
    """One metric read against both axes, and the t2 pair's gap over its range."""
    v = np.array([r[metric] for r in rows])
    spread = float(v.max() - v.min())
    by_name = {r["model"]: r for r in rows}
    pair = _pair_gap(by_name, metric)
    return {
        "metric": metric,
        "r_margin": float(np.corrcoef(v, axes.margin)[0, 1]),
        "r_picks": float(np.corrcoef(v, axes.log_picks)[0, 1]),
        SHORT: by_name.get(SHORT, {}).get(metric),
        LONG: by_name.get(LONG, {}).get(metric),
        "pair_gap_over_range": pair / spread if spread > 0 else float("nan"),
    }


def print_summary(summary: list[dict], n_checkpoints: int, axes: Axes) -> None:
    print("\n=== metric against each axis, over "
          f"{n_checkpoints} checkpoints ===")
    print(f"{'metric':>14s} {'r(strength)':>12s} {'r(training)':>12s} "
          f"{SHORT:>10s} {LONG:>9s} {'gap/range':>10s}")
    for rec in summary:
        print(f"{rec['metric']:>14s} {rec['r_margin']:12.3f} {rec['r_picks']:12.3f} "
              f"{pair_cell(rec[SHORT], 10)} {pair_cell(rec[LONG], 9)} "
              f"{rec['pair_gap_over_range']:10.3f}")
    print(f"\nThe two axes correlate at "
          f"{axes.correlation():.3f} over these checkpoints, "
          "so only the last column identifies anything on its own.")


def run(args: argparse.Namespace) -> None:
    table = CardTable(args.cards_path)
    inputs = read_inputs(args, table)

    rows = []
    paths = dpl.agents(args, AGENTS)
    checkpoints = {name: paths[subject.agent] for name, subject in SUBJECTS.items()}
    for name, runner in iter_runners(table, args.batch, checkpoints):
        rows.append(checkpoint_row(name, runner, inputs))
        print(f"  {name}: {rows[-1]}")

    axes = Axes.of(rows)
    summary = [metric_summary(m, rows, axes) for m in METRICS]
    print_summary(summary, len(rows), axes)

    write_json(args.out_dir / OUTPUT,
               {"checkpoints": rows, "summary": summary,
                "axis_correlation": axes.correlation()})
    print(f"wrote {args.out_dir / OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
