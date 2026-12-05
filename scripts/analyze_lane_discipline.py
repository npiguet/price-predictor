"""When does a drafter leave the lane it has already committed to, and what does it take?

``analyze_pick_quality.py`` measures the *quality* of the off-lane picks an agent
made, anchored on the drafter's **eventual** top-2 colours. This script anchors on
the **running** lane instead -- the top-2 of the cards picked so far -- because
only that explains a choice at the moment it was made. The eventual lane counts a
successful colour switch as on-lane in hindsight, which answers a different
question.

Reports, in the order the gen-4 write-up uses them:

1. ``scope``       -- what fraction of picks offer a real colour choice at all.
2. ``leave-lane``  -- P(leave the lane) by how much better the best off-lane card
                      is than the best on-lane one, per pack, with the
                      selectivity ratio.
3. ``quality``     -- mean score of the off-lane card taken, and how often it was
                      the pack's best, split by chosen vs forced.
4. ``conversion``  -- how often each kind of pick reaches the built deck, with
                      the mana-base control.
5. ``forced-deck`` -- pod-relative ``deck_score`` by how many forced picks the
                      drafter ended up playing.

Definitions shared by every report
----------------------------------
*Running lane* -- the top-2 colours of the drafter's picks so far. A pick is scored
only once the drafter holds ``--min-pool`` coloured cards with ``--min-second`` in
its second colour, and is skipped while its 2nd and 3rd colours are level, since
the lane is then ambiguous. About a fifth of picks never qualify.

*Scored card* -- carries ``shrunk_play_score`` and has at least ``--min-obs``
in-deck observations. The threshold removes the basic lands, which fill booster
slots but are taken at mean pick 14.6 of 15 and are nobody's choice.

*Chosen vs forced* -- an off-lane pick is **chosen** when the pack still held an
on-lane scored card, and **forced** when it did not. Only chosen picks are
decisions, and only they enter reports 1 and 2.

*Colours* -- colourless cards are excluded throughout; a gold card is off-lane
unless the lane covers every colour in it.

Usage
-----
    G=models/draft/agent/gen4

    python scripts/analyze_lane_discipline.py \\
        --drafts $G/lr1e-5_t2all_decay0.3-yardstick-v-forge-drafts.jsonl \\
        --drafts $G/lr1e-5_t2all_nodecay-yardstick-v-forge-drafts.jsonl \\
        --winnability-labels <winnability-labels.txt>

Pass ``--report`` to print one section instead of all of them.
"""

from __future__ import annotations

import argparse
import statistics as st
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from _lib.rates import Rate
from draft_corpus_common import (
    ColourResolver,
    Decision,
    Lane,
    add_agents_argument,
    add_corpus_arguments,
    add_winnability_labels_arguments,
    agents_from,
    mana_base_width,
    play_score,
    ranked_colours,
    read_records,
    seat_decisions,
)

from draft.application.draft_training_common import leave_one_out_rewards
from draft.domain.draft_geometry import DraftGeometry, DraftRecord

# Gap buckets on shrunk_play_score: best off-lane card minus best on-lane card.
BUCKETS = [(-9.0, -0.05, "much worse"), (-0.05, -0.01, "worse"),
           (-0.01, 0.01, "level"), (0.01, 0.05, "better"), (0.05, 9.0, "much better")]
GAP_PICK_CAP = 10   # the last third of a pack is leftovers; the gap means little there


@dataclass(frozen=True)
class LaneRule:
    """When a drafter's running lane counts: once it holds ``min_pool`` coloured
    cards with ``min_second`` in its second colour."""

    min_pool: int
    min_second: int

    def running_lane(self, counts: Counter) -> set[str] | None:
        """Top-2 colours of what the drafter has picked so far, or None if not committed.

        Returns None while the pool is too small, while the second colour is too
        thin, and while the 2nd and 3rd colours are tied -- the lane is not a fact
        about the drafter yet, so scoring a departure from it would be noise.
        """
        if sum(counts.values()) < self.min_pool:
            return None
        ranked = ranked_colours(counts)
        if len(ranked) < 2 or ranked[1][1] < self.min_second:
            return None
        if len(ranked) > 2 and ranked[2][1] == ranked[1][1]:
            return None
        return {ranked[0][0], ranked[1][0]}


@dataclass(frozen=True)
class DrafterView:
    """One drafter of one draft, with its pod-relative reward (None without a baseline)."""

    record: DraftRecord
    geometry: DraftGeometry
    index: int
    reward: float | None


@dataclass
class DrafterState:
    """What a drafter's walk through its picks has accumulated so far."""

    agent: str
    width: int
    counts: Counter
    played_forced: int = 0


@dataclass(frozen=True)
class PickView:
    """One pick taken inside a running lane: the cards on offer, split by lane."""

    agent: str
    decision: Decision
    lane: Lane
    in_deck: bool
    scored_legal: list[str]
    on: list[str]
    off: list[str]

    @property
    def broke(self) -> bool:
        return self.lane.off(self.decision.taken)

    @property
    def gap_offered(self) -> bool:
        """Both kinds on offer, and a pack still worth choosing from."""
        return bool(self.on and self.off) and self.decision.pick <= GAP_PICK_CAP

    def on_lane_left(self, scores: dict[str, float]) -> bool:
        """The pack still held a scored on-lane card besides the one taken."""
        return has_on_lane(self.decision.legal[1:], self.lane, scores)


def has_on_lane(cards, lane: Lane, scores: dict[str, float]) -> bool:
    return any(lane.on(x) and x in scores for x in cards)


def scope_kind(on: list[str], off: list[str]) -> str:
    """Does this pick offer a colour choice at all?"""
    return ("both available" if on and off else
            "no on-lane card (forced)" if off else
            "no off-lane card" if on else "nothing scored")


@dataclass
class LeaveTally:
    """Report 2: whether a drafter left its lane, by the gap between the best
    off-lane and the best on-lane card, and where a break reached the deck."""

    scores: dict[str, float]
    gap: dict[tuple[str, int, int], Rate] = field(default_factory=lambda: defaultdict(Rate))
    breaks: Counter = field(default_factory=Counter)        # breaks on a worse card
    reached_deck: dict[tuple[str, str], Rate] = field(       # (agent, worse/better)
        default_factory=lambda: defaultdict(Rate))

    def observe(self, view: PickView) -> None:
        a, decision = view.agent, view.decision
        gap = (max(self.scores[x] for x in view.off)
               - max(self.scores[x] for x in view.on))
        b = next(k for k, (lo, hi, _) in enumerate(BUCKETS) if lo <= gap < hi)
        self.gap[(a, decision.pack, b)].add(view.broke)
        if view.broke:
            self._break(a, gap, view.in_deck)

    def _break(self, a: str, gap: float, in_deck: bool) -> None:
        if gap < -0.01:
            self.breaks[a] += 1
            side = "worse"
        elif gap > 0.01:
            side = "better"
        else:
            return
        self.reached_deck[(a, side)].add(in_deck)


@dataclass
class QualityTally:
    """Report 3: the off-lane card taken, per (agent, chosen/forced)."""

    scores: dict[str, float]
    taken: dict[tuple[str, str], list[float]] = field(default_factory=lambda: defaultdict(list))
    best: dict[tuple[str, str], Rate] = field(default_factory=lambda: defaultdict(Rate))
    picks: Counter = field(default_factory=Counter)        # (agent, kind), every kind

    def observe(self, view: PickView, kind: str) -> None:
        self.picks[(view.agent, kind)] += 1
        card = view.decision.taken
        if kind == "on lane" or card not in self.scores:
            return
        self.taken[(view.agent, kind)].append(self.scores[card])
        scored = [self.scores[x] for x in view.scored_legal]
        if len(scored) >= 2:
            self.best[(view.agent, kind)].add(self.scores[card] >= max(scored))


@dataclass
class ConversionTally:
    """Report 4: how often each kind of pick reaches the built deck."""

    reached: dict[tuple[str, str], Rate] = field(default_factory=lambda: defaultdict(Rate))
    forced_two_colour: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))
    width: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))


class Walk:
    """One pass over the corpora, feeding each pick to the report tallies."""

    def __init__(self, colours, scores, rule: LaneRule) -> None:
        self.colours, self.scores, self.rule = colours, scores, rule
        self.drafters: Counter = Counter()
        self.scope: dict[str, Counter] = defaultdict(Counter)         # report 1
        self.leave = LeaveTally(scores)                                # report 2
        self.quality = QualityTally(scores)                            # report 3
        self.conversion = ConversionTally()                            # report 4
        self.by_forced: dict = defaultdict(lambda: defaultdict(list))  # report 5

    def run(self, paths) -> None:
        for path in paths:
            for record, geo in read_records(path):
                rewards = leave_one_out_rewards(record)
                # A drafter whose pod has no other scored drafter has no baseline.
                scored = sum(s.deck_score is not None for s in record.drafters)
                for i in range(len(record.drafters)):
                    self._drafter(DrafterView(record, geo, i, rewards[i] if scored > 1 else None))

    def _drafter(self, view: DrafterView) -> None:
        drafter = view.record.drafters[view.index]
        a = drafter.agent
        deck = Counter(drafter.deck)
        self.drafters[a] += 1
        state = DrafterState(a, mana_base_width(drafter.deck), Counter())
        self.conversion.width[a].append(state.width)

        for decision in seat_decisions(view.record, view.geometry, view.index):
            in_deck = deck[decision.taken] > 0
            if in_deck:
                deck[decision.taken] -= 1
            self._decision(state, decision, in_deck)

        if view.reward is not None:
            self.by_forced[a][min(state.played_forced, 2)].append(view.reward)

    def _decision(self, state: DrafterState, decision: Decision, in_deck: bool) -> None:
        lane_colours = self.rule.running_lane(state.counts)
        if lane_colours is not None:
            lane = Lane(frozenset(lane_colours), self.colours)
            self._pick(state.agent, decision, lane, in_deck)
            self._forced(state, decision, lane, in_deck)
        for colour in self.colours(decision.taken):
            state.counts[colour] += 1

    def _forced(self, state: DrafterState, decision: Decision, lane: Lane, in_deck: bool) -> None:
        if not lane.off(decision.taken) or has_on_lane(decision.legal[1:], lane, self.scores):
            return
        state.played_forced += in_deck
        if state.width == 2:
            self.conversion.forced_two_colour[state.agent].add(in_deck)

    def _pick(self, a, decision: Decision, lane: Lane, in_deck) -> None:
        scored_legal = [x for x in decision.legal if x in self.scores]
        on = [x for x in scored_legal if lane.on(x)]
        off = [x for x in scored_legal if lane.off(x)]
        view = PickView(a, decision, lane, in_deck, scored_legal, on, off)
        self.scope[a][scope_kind(on, off)] += 1
        if view.gap_offered:
            self.leave.observe(view)
        if self.colours(decision.taken):
            self._classify(view)

    def _classify(self, view: PickView) -> None:
        """Reports 3-5: an on-lane, chosen or forced pick."""
        if not view.broke:
            kind = "on lane"
        else:
            kind = "chosen" if view.on_lane_left(self.scores) else "forced"
        self.quality.observe(view, kind)
        self.conversion.reached[(view.agent, kind)].add(view.in_deck)


def pct(rate: Rate) -> str:
    return rate.percent(sign=" %")


def report_scope(w, agents: tuple[str, ...]) -> None:
    print("\n1. what fraction of picks offer a colour choice (picks with a running lane)\n")
    print(f"{'':<28}" + "".join(f"{a:>22}" for a in agents))
    for k in ("both available", "no on-lane card (forced)", "no off-lane card", "nothing scored"):
        row = ""
        for a in agents:
            tot = sum(w.scope[a].values())
            row += f"{100 * w.scope[a][k] / tot:>13.1f}%{w.scope[a][k] / w.drafters[a]:>9.1f}"
        print(f"{k:<28}{row}")
    print("   (second figure in each pair = picks per draft)")


def _leave_row(leave: LeaveTally, a: str, pack: int) -> str:
    cells = "".join(f"{pct(leave.gap[(a, pack, k)]):>13}" for k in range(len(BUCKETS)))
    good = leave.gap[(a, pack, 3)] + leave.gap[(a, pack, 4)]
    bad = leave.gap[(a, pack, 0)] + leave.gap[(a, pack, 1)]
    ratio = ((good.hits / good.total) / (bad.hits / bad.total)
             if good.total and bad.total and bad.hits else float("nan"))
    return f"{a + ', pack ' + str(pack):<22}{cells}{ratio:>8.1f}x"


def report_leave_lane(w, agents: tuple[str, ...]) -> None:
    leave = w.leave
    print(f"\n2. P(leave the lane) by the gap, per pack   (picks 1-{GAP_PICK_CAP})\n")
    head = "".join(f"{n:>13}" for _, _, n in BUCKETS)
    print(f"{'agent and pack':<22}{head}{'ratio':>9}")
    for a in agents:
        for pack in (1, 2, 3):
            print(_leave_row(leave, a, pack))
    print("\n   breaks on a worse card per draft, and how often they reach the deck:")
    for a in agents:
        conv_w, conv_b = leave.reached_deck[(a, "worse")], leave.reached_deck[(a, "better")]
        print(f"     {a:<12}{leave.breaks[a] / w.drafters[a]:>6.2f} per draft   "
              f"reaches deck {pct(conv_w):>7} (against {pct(conv_b)} for breaks on a better card)")


def report_quality(w, agents: tuple[str, ...]) -> None:
    quality = w.quality
    print("\n3. the off-lane card taken: mean score, and how often it was the pack's best\n")
    print(f"{'agent':<14}" + "".join(f"{k:>34}" for k in ("chosen", "forced")))
    print(f"{'':<14}"
          + "".join(f"{'score':>13}{'took best':>11}{'per draft':>10}" for _ in range(2)))
    for a in agents:
        row = ""
        for k in ("chosen", "forced"):
            row += (f"{st.fmean(quality.taken[(a, k)]):>+13.4f}{pct(quality.best[(a, k)]):>11}"
                    f"{quality.picks[(a, k)] / w.drafters[a]:>10.1f}")
        print(f"{a:<14}{row}")


def report_conversion(w, agents: tuple[str, ...]) -> None:
    conversion = w.conversion
    print("\n4. share of picks that reach the built deck\n")
    print(f"{'agent':<14}" + "".join(f"{k:>18}" for k in ("on lane", "chosen", "forced"))
          + f"{'mana base':>12}{'forced, 2-colour decks':>24}")
    for a in agents:
        row = "".join(f"{pct(conversion.reached[(a, k)]):>18}"
                      for k in ("on lane", "chosen", "forced"))
        print(f"{a:<14}{row}{st.fmean(conversion.width[a]):>12.2f}"
              f"{pct(conversion.forced_two_colour[a]):>24}")


def report_forced_deck(w, agents: tuple[str, ...]) -> None:
    print("\n5. pod-relative deck_score by how many forced picks the drafter played\n")
    print(f"{'agent':<14}"
          + "".join(f"{k:>16}" for k in ("played none", "played one", "two or more")))
    for a in agents:
        print(f"{a:<14}" + "".join(
            f"{st.fmean(w.by_forced[a][k]):>+16.3f}" if w.by_forced[a][k] else f"{'-':>16}"
            for k in (0, 1, 2)))
    for a in agents:
        print(f"     {a:<12} n = " + ", ".join(str(len(w.by_forced[a][k])) for k in (0, 1, 2)))


REPORTS = {"scope": report_scope, "leave-lane": report_leave_lane, "quality": report_quality,
           "conversion": report_conversion, "forced-deck": report_forced_deck}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_arguments(ap, drafts_help=(
        "corpus to pool into the reports; repeatable. The reports pool every corpus, "
        "so a LABEL= prefix is accepted and unused."))
    add_winnability_labels_arguments(ap)
    ap.add_argument("--min-pool", type=int, default=5,
                    help="coloured cards the drafter must hold before it has a lane")
    ap.add_argument("--min-second", type=int, default=2,
                    help="cards required in the drafter's second colour")
    ap.add_argument("--report", choices=sorted(REPORTS), action="append")
    add_agents_argument(ap, default_text="every label seen")
    args = ap.parse_args()

    scores = play_score(args.winnability_labels, args.min_obs)
    print(f"{len(scores)} cards scored with >= {args.min_obs} in-deck observations")
    colours = ColourResolver(args.cards_path)
    walk = Walk(colours, scores, LaneRule(args.min_pool, args.min_second))
    walk.run([corpus.path for corpus in args.drafts])
    agents = reported_agents(walk, agents_from(args))
    for name in (args.report or list(REPORTS)):
        REPORTS[name](walk, agents)


def reported_agents(walk, wanted: tuple[str, ...] | None) -> tuple[str, ...]:
    """The ``--agents`` labels the corpus seated, in their order, else every label
    it drafted, in name order. A label it never seated has no row."""
    if wanted:
        return tuple(a for a in wanted if a in walk.drafters)
    return tuple(sorted(walk.drafters))


if __name__ == "__main__":
    main()
