"""When does a drafter leave the lane it has already committed to, and what does it take?

``analyze_pick_quality.py`` measures the *quality* of the off-lane picks an agent
made, anchored on the seat's **eventual** top-2 colours. This script anchors on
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
                      seat ended up playing.

Definitions shared by every report
----------------------------------
*Running lane* -- the top-2 colours of the seat's picks so far. A pick is scored
only once the seat holds ``--min-pool`` coloured cards with ``--min-second`` in
its second colour, and is skipped while its 2nd and 3rd colours are level, since
the lane is then ambiguous. About a fifth of picks never qualify.

*Scored card* -- carries ``shrunk_score_play`` and has at least ``--min-obs``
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
        --winrates <cards-win-rates.txt>

Pass ``--report`` to print one section instead of all of them.
"""

from __future__ import annotations

import argparse
import statistics as st
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from draft_corpus_common import (
    ColourResolver,
    Decision,
    Lane,
    mana_base_width,
    parse_drafts_arg,
    read_records,
    score_play,
    seat_decisions,
)

from draft.application.draft_training_common import leave_one_out_rewards
from draft.domain.draft_geometry import DraftGeometry, DraftRecord

# Gap buckets on shrunk_score_play: best off-lane card minus best on-lane card.
BUCKETS = [(-9.0, -0.05, "much worse"), (-0.05, -0.01, "worse"),
           (-0.01, 0.01, "level"), (0.01, 0.05, "better"), (0.05, 9.0, "much better")]
GAP_PICK_CAP = 10   # the last third of a pack is leftovers; the gap means little there


def running_lane(counts: Counter, min_pool: int, min_second: int) -> set[str] | None:
    """Top-2 colours of what the seat has picked so far, or None if not committed.

    Returns None while the pool is too small, while the second colour is too
    thin, and while the 2nd and 3rd colours are tied -- the lane is not a fact
    about the seat yet, so scoring a departure from it would be noise.
    """
    if sum(counts.values()) < min_pool:
        return None
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ranked) < 2 or ranked[1][1] < min_second:
        return None
    if len(ranked) > 2 and ranked[2][1] == ranked[1][1]:
        return None
    return {ranked[0][0], ranked[1][0]}


@dataclass(frozen=True)
class SeatView:
    """One seat of one draft, with its pod-relative reward (None without a baseline)."""

    record: DraftRecord
    geometry: DraftGeometry
    index: int
    reward: float | None


@dataclass
class SeatState:
    """What a seat's walk through its picks has accumulated so far."""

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


def scope_kind(on: list[str], off: list[str]) -> str:
    """Does this pick offer a colour choice at all?"""
    return ("both available" if on and off else
            "no on-lane card (forced)" if off else
            "no off-lane card" if on else "nothing scored")


class Walk:
    """One pass over the corpora, accumulating everything every report needs."""

    def __init__(self, colours, scores, args) -> None:
        self.colours, self.scores, self.args = colours, scores, args
        self.seats: Counter = Counter()
        self.scope: dict = defaultdict(Counter)
        self.gap: dict = defaultdict(lambda: [0, 0])        # (agent,pack,bucket)
        self.breaks: Counter = Counter()                    # break on a worse card
        self.break_conv: dict = defaultdict(lambda: [0, 0])  # (agent, worse/better)
        self.qual: dict = defaultdict(list)                 # (agent, chosen/forced)
        self.best: dict = defaultdict(lambda: [0, 0])
        self.kind_n: Counter = Counter()
        self.conv: dict = defaultdict(lambda: [0, 0])       # (agent, on/chosen/forced)
        self.conv2: dict = defaultdict(lambda: [0, 0])      # two-colour decks only
        self.width: dict = defaultdict(list)
        self.by_forced: dict = defaultdict(lambda: defaultdict(list))

    def run(self, paths) -> None:
        for path in paths:
            for record, geo in read_records(path):
                rewards = leave_one_out_rewards(record)
                # A seat whose pod has no other scored seat has no baseline.
                scored = sum(s.deck_score is not None for s in record.seats)
                for i in range(len(record.seats)):
                    self._seat(SeatView(record, geo, i, rewards[i] if scored > 1 else None))

    def _seat(self, view: SeatView) -> None:
        seat = view.record.seats[view.index]
        a = seat.agent
        deck = Counter(seat.deck)
        self.seats[a] += 1
        state = SeatState(a, mana_base_width(seat.deck), Counter())
        self.width[a].append(state.width)

        for decision in seat_decisions(view.record, view.geometry, view.index):
            in_deck = deck[decision.taken] > 0
            if in_deck:
                deck[decision.taken] -= 1
            self._decision(state, decision, in_deck)

        if view.reward is not None:
            self.by_forced[a][min(state.played_forced, 2)].append(view.reward)

    def _decision(self, state: SeatState, decision: Decision, in_deck: bool) -> None:
        lane_colours = running_lane(state.counts, self.args.min_pool, self.args.min_second)
        if lane_colours is not None:
            lane = Lane(frozenset(lane_colours), self.colours)
            self._pick(state.agent, decision, lane, in_deck)
            self._forced(state, decision, lane, in_deck)
        for c2 in self.colours(decision.taken):
            state.counts[c2] += 1

    def _forced(self, state: SeatState, decision: Decision, lane: Lane, in_deck: bool) -> None:
        if not lane.off(decision.taken) or self._has_on_lane(decision.legal[1:], lane):
            return
        state.played_forced += in_deck
        if state.width == 2:
            c = self.conv2[state.agent]
            c[0] += in_deck
            c[1] += 1

    def _has_on_lane(self, cards, lane: Lane) -> bool:
        return any(lane.on(x) and x in self.scores for x in cards)

    def _pick(self, a, decision: Decision, lane: Lane, in_deck) -> None:
        scored_legal = [x for x in decision.legal if x in self.scores]
        on = [x for x in scored_legal if lane.on(x)]
        off = [x for x in scored_legal if lane.off(x)]
        view = PickView(a, decision, lane, in_deck, scored_legal, on, off)
        self.scope[a][scope_kind(on, off)] += 1
        if view.gap_offered:
            self._gap(view)
        # 3-5. every pick with a lane, classified on-lane / chosen / forced
        if self.colours(decision.taken):
            self._classify(view)

    def _gap(self, view: PickView) -> None:
        """Reports 1-2's gap cell, and where a break reaches the deck."""
        a, decision = view.agent, view.decision
        gap = max(self.scores[x] for x in view.off) - max(self.scores[x] for x in view.on)
        b = next(k for k, (lo, hi, _) in enumerate(BUCKETS) if lo <= gap < hi)
        cell = self.gap[(a, decision.pack, b)]
        cell[0] += view.broke
        cell[1] += 1
        if view.broke:
            self._break_conversion(a, gap, view.in_deck)

    def _break_conversion(self, a: str, gap: float, in_deck: bool) -> None:
        if gap < -0.01:
            self.breaks[a] += 1
            side = "worse"
        elif gap > 0.01:
            side = "better"
        else:
            return
        c = self.break_conv[(a, side)]
        c[0] += in_deck
        c[1] += 1

    def _classify(self, view: PickView) -> None:
        a, decision = view.agent, view.decision
        if not view.broke:
            k = "on lane"
        else:
            k = "chosen" if self._has_on_lane(decision.legal[1:], view.lane) else "forced"
            self._record_quality(view, k)
        self.kind_n[(a, k)] += 1
        c = self.conv[(a, k)]
        c[0] += view.in_deck
        c[1] += 1

    def _record_quality(self, view: PickView, k: str) -> None:
        card = view.decision.taken
        if card not in self.scores:
            return
        a = view.agent
        self.qual[(a, k)].append(self.scores[card])
        scored = [self.scores[x] for x in view.scored_legal]
        if len(scored) >= 2:
            bc = self.best[(a, k)]
            bc[0] += self.scores[card] >= max(scored)
            bc[1] += 1


def pct(cell) -> str:
    return f"{100 * cell[0] / cell[1]:.1f} %" if cell[1] else "-"


def report_scope(w, agents: tuple[str, ...]) -> None:
    print("\n1. what fraction of picks offer a colour choice (picks with a running lane)\n")
    print(f"{'':<28}" + "".join(f"{a:>22}" for a in agents))
    for k in ("both available", "no on-lane card (forced)", "no off-lane card", "nothing scored"):
        row = ""
        for a in agents:
            tot = sum(w.scope[a].values())
            row += f"{100 * w.scope[a][k] / tot:>13.1f}%{w.scope[a][k] / w.seats[a]:>9.1f}"
        print(f"{k:<28}{row}")
    print("   (second figure in each pair = picks per draft)")


def _leave_row(w, a: str, pack: int) -> str:
    cells = "".join(f"{pct(w.gap[(a, pack, k)]):>13}" for k in range(len(BUCKETS)))
    good = [sum(w.gap[(a, pack, k)][j] for k in (3, 4)) for j in (0, 1)]
    bad = [sum(w.gap[(a, pack, k)][j] for k in (0, 1)) for j in (0, 1)]
    ratio = ((good[0] / good[1]) / (bad[0] / bad[1])
             if good[1] and bad[1] and bad[0] else float("nan"))
    return f"{a + ', pack ' + str(pack):<22}{cells}{ratio:>8.1f}x"


def report_leave_lane(w, agents: tuple[str, ...]) -> None:
    print(f"\n2. P(leave the lane) by the gap, per pack   (picks 1-{GAP_PICK_CAP})\n")
    head = "".join(f"{n:>13}" for _, _, n in BUCKETS)
    print(f"{'agent and pack':<22}{head}{'ratio':>9}")
    for a in agents:
        for pack in (1, 2, 3):
            print(_leave_row(w, a, pack))
    print("\n   breaks on a worse card per draft, and how often they reach the deck:")
    for a in agents:
        conv_w, conv_b = w.break_conv[(a, "worse")], w.break_conv[(a, "better")]
        print(f"     {a:<12}{w.breaks[a] / w.seats[a]:>6.2f} per draft   "
              f"reaches deck {pct(conv_w):>7} (against {pct(conv_b)} for breaks on a better card)")


def report_quality(w, agents: tuple[str, ...]) -> None:
    print("\n3. the off-lane card taken: mean score, and how often it was the pack's best\n")
    print(f"{'agent':<14}" + "".join(f"{k:>34}" for k in ("chosen", "forced")))
    print(f"{'':<14}"
          + "".join(f"{'score':>13}{'took best':>11}{'per draft':>10}" for _ in range(2)))
    for a in agents:
        row = ""
        for k in ("chosen", "forced"):
            row += (f"{st.fmean(w.qual[(a, k)]):>+13.4f}{pct(w.best[(a, k)]):>11}"
                    f"{w.kind_n[(a, k)] / w.seats[a]:>10.1f}")
        print(f"{a:<14}{row}")


def report_conversion(w, agents: tuple[str, ...]) -> None:
    print("\n4. share of picks that reach the built deck\n")
    print(f"{'agent':<14}" + "".join(f"{k:>18}" for k in ("on lane", "chosen", "forced"))
          + f"{'mana base':>12}{'forced, 2-colour decks':>24}")
    for a in agents:
        row = "".join(f"{pct(w.conv[(a, k)]):>18}" for k in ("on lane", "chosen", "forced"))
        print(f"{a:<14}{row}{st.fmean(w.width[a]):>12.2f}{pct(w.conv2[a]):>24}")


def report_forced_deck(w, agents: tuple[str, ...]) -> None:
    print("\n5. pod-relative deck_score by how many forced picks the seat played\n")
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
    ap.add_argument("--drafts", action="append", required=True, metavar="PATH")
    ap.add_argument("--cards-path", type=Path, required=True)
    ap.add_argument("--winrates", type=Path, required=True)
    ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--min-pool", type=int, default=5,
                    help="coloured cards the seat must hold before it has a lane")
    ap.add_argument("--min-second", type=int, default=2,
                    help="cards required in the seat's second colour")
    ap.add_argument("--report", choices=sorted(REPORTS), action="append")
    ap.add_argument("--agents", default=None,
                    help="comma-separated mix labels to report (default: every label seen)")
    args = ap.parse_args()

    scores = score_play(args.winrates, args.min_obs)
    print(f"{len(scores)} cards scored with >= {args.min_obs} in-deck observations")
    colours = ColourResolver(args.cards_path)
    walk = Walk(colours, scores, args)
    walk.run([parse_drafts_arg(d)[1] for d in args.drafts])
    agents = reported_agents(walk, args.agents)
    for name in (args.report or list(REPORTS)):
        REPORTS[name](walk, agents)


def reported_agents(walk, wanted: str | None) -> tuple[str, ...]:
    """The ``--agents`` labels, else every label the corpus seated, in name order."""
    if wanted:
        return tuple(a.strip() for a in wanted.split(","))
    return tuple(sorted(walk.seats))


if __name__ == "__main__":
    main()
