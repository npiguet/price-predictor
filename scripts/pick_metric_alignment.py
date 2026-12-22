"""Which winnability-label axis does an agent's pick order actually follow?

``analyze_pick_quality.py`` scores picks on one quality scale, ``play_score``,
which is a net-winning-influence measure and the closest thing in
``winnability-labels.txt`` to raw card power. The encoder (spec
2026-05-03-card-winnability-pretraining) is trained on five axes, and there is no
reason the drafter's preferences should line up with that one.

For every pick this measures where the taken card sat in the pack under each
axis, as a percentile among the cards that were still available:

  align  - mean percentile rank of the taken card (0.5 = indifferent to the
           axis, 1.0 = always takes the pack's maximum)
  top1   - share of decisions taking the axis's argmax outright

Axes compared, all shrunk forms:

  play_score   net winning influence on the play (the incumbent scale)
  draw_score   net winning influence on the draw
  played_rate  how often the card gets cast when it is in a deck
  cast_lift    how much casting it changes the result, net of deck quality
  color_lift   affinity for the colours this drafter ended up in: the mean of
               color_lift_X over the drafter's eventual top-2 colours

Metrics inter-correlate, so a high alignment on one axis does not mean the agent
reads that axis. The pairwise Spearman table printed at the end is what bounds
that interpretation.

Two filters restrict this to picks that were real choices, and both move the
numbers, so quote them alongside any figure this produces.

``--min-obs`` (default 20) drops cards with too few in-deck observations to
carry a meaningful label. In practice this is the basic lands: they fill a few
per cent of booster slots and are taken at mean pick 14.6 of 15, so scoring
those picks measures nothing about preference. ``cast_lift`` is unaffected,
having already excluded them by needing both played and not-played counts.

``--min-choices`` (default 5) skips a pick unless that many cards left in the
pack carry a label, dropping the tail where the choice is between two or three
leftovers.

Both cuts work the same way. A forced pick lands mid-pack whatever the agent
prefers, so leaving those picks in pulls every agent towards 0.5. Dropping both
lowers the reference levels by about 0.05 and shrinks the candidates' leads over
them by a fifth or more.

Usage
-----
    G=models/draft/agent/gen4

    python scripts/pick_metric_alignment.py \
        --drafts "t2all_decay0.3=$G/lr1e-5_t2all_decay0.3-yardstick-v-forge-drafts.jsonl" \
        --winnability-labels <winnability-labels.txt>

The write-up quotes each candidate's *paired* lead: its ``align`` minus the
``gen1`` align in the same corpus block, never against a gen-1 figure from
another corpus. The references are re-measured in every pod, and the pairing is
what separates candidates tied on the raw percentile.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from _lib.corpora import load_winnability_labels
from _lib.markdown import banner
from _lib.stats import spearman
from draft_corpus_common import (
    ColourResolver,
    parse_drafts_arg,
    read_records,
    seat_decisions,
    top_two_colours,
)

from cards.domain.mana_cost import WUBRG

AXES = ["play_score", "draw_score", "played_rate", "cast_lift"]
ALL_AXES = AXES + ["color_lift"]


def load_label_axes(path: Path, min_obs: int) -> dict:
    """card -> {axis: value}, keeping cards with enough in-deck observations."""
    columns = {**{axis: f"shrunk_{axis}" for axis in AXES},
               **{f"cl_{c}": f"shrunk_color_lift_{c}" for c in WUBRG}}
    return {name: {key: row[col] for key, col in columns.items() if row[col] is not None}
            for name, row in load_winnability_labels(path, min_obs).items()}


def percentile(values: list, taken: float) -> float:
    """Midrank percentile of ``taken`` among ``values`` (which includes it)."""
    below = sum(1 for v in values if v < taken)
    equal = sum(1 for v in values if v == taken)
    return (below + (equal - 1) / 2.0) / (len(values) - 1)


def axis_value(wr: dict, axis: str, lane: list[str]):
    """``card -> value`` on one axis; ``color_lift`` averages over the drafter's lane."""
    if axis != "color_lift":
        return lambda card: (wr.get(card) or {}).get(axis)

    def value(card):
        row = wr.get(card)
        if not row:
            return None
        vs = [row[f"cl_{c}"] for c in lane if f"cl_{c}" in row]
        return sum(vs) / len(vs) if vs else None

    return value


def _rank_of_taken(value_of, decision, min_choices: int) -> tuple[float, int] | None:
    """``(percentile, top-1 hit)`` of the taken card on one axis, or None when the
    pick carries no label or fewer than ``min_choices`` labelled cards remain."""
    tv = value_of(decision.taken)
    if tv is None:
        return None
    vs = [v for v in map(value_of, decision.legal) if v is not None]
    if len(vs) < min_choices:
        return None
    return percentile(vs, tv), 1 if tv >= max(vs) else 0


class AlignmentTally:
    """agent -> axis -> ``[sum of percentiles, top-1 count, decisions]``."""

    def __init__(self, min_choices: int) -> None:
        self.acc: dict = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0]))
        self.min_choices = min_choices

    def add_decision(self, agent: str, values: dict, decision) -> None:
        for axis, value_of in values.items():
            ranked = _rank_of_taken(value_of, decision, self.min_choices)
            if ranked is None:
                continue
            cell = self.acc[agent][axis]
            cell[0] += ranked[0]
            cell[1] += ranked[1]
            cell[2] += 1


def alignment(path: Path, wr: dict, colours: ColourResolver, min_choices: int) -> dict:
    """agent -> axis -> ``[sum of percentiles, top-1 count, decisions]``."""
    tally = AlignmentTally(min_choices)
    for record, geom in read_records(path):
        for drafter_index, drafter in enumerate(record.drafters):
            lane = sorted(top_two_colours(geom.draft_pool(record, drafter_index), colours))
            values = {axis: axis_value(wr, axis, lane) for axis in ALL_AXES}
            for decision in seat_decisions(record, geom, drafter_index):
                tally.add_decision(drafter.agent, values, decision)
    return tally.acc


def report_alignment(label: str, acc: dict) -> None:
    banner(label)
    print(f"     {'agent':14s} {'axis':12s} {'align':>7s} {'top1':>7s} {'picks':>9s}")
    for agent in sorted(acc):
        for axis in ALL_AXES:
            s, top1, n = acc[agent][axis]
            if not n:
                continue
            print(f"     {agent:14s} {axis:12s} {s/n:7.3f} {top1/n*100:6.1f}% {n:9d}")
    print()


def report_axis_correlations(wr: dict) -> None:
    banner("pairwise Spearman between axes, over the labelled card population")
    names = AXES + [f"cl_{c}" for c in WUBRG]
    print(f"     {'':12s}" + "".join(f"{a[:11]:>12s}" for a in names))
    for a in names:
        row = f"     {a:12s}"
        for b in names:
            pairs = [(r[a], r[b]) for r in wr.values() if a in r and b in r]
            rho = spearman(*zip(*pairs)) if len(pairs) > 100 else float("nan")
            row += f"{rho:12.2f}"
        print(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts", action="append", required=True)
    ap.add_argument("--cards-path", type=Path, required=True)
    ap.add_argument("--winnability-labels", required=True)
    ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--min-choices", type=int, default=5)
    args = ap.parse_args()

    wr = load_label_axes(Path(args.winnability_labels), args.min_obs)
    colours = ColourResolver(args.cards_path)
    print(f"winnability labels: {len(wr)} cards with >= {args.min_obs} in-deck observations")

    for spec in args.drafts:
        label, path = parse_drafts_arg(spec)
        report_alignment(label, alignment(path, wr, colours, args.min_choices))
    report_axis_correlations(wr)


if __name__ == "__main__":
    main()
