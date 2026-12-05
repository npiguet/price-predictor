"""Chart the prefix-deck-value data. Two views, one renderer.

``--view by-pick`` (default) -- three panels over picks 1-45:

  1  level -- score of the deck the builder makes from the first t picks
  2  step  -- level(t) - level(t-1), the same drafter against itself
  3  gap   -- gen-4's lead over each reference at the same prefix length

``--view by-level`` -- the step plotted against the level it started from, over
picks 24-45. This separates two things the by-pick view confounds. Gen-4's
*observed* step is smaller than Forge's simply because gen-4 drafts at levels
where every agent gains less; at the same level the ordering reverses and gen-4
gains most. Three regimes, and the flanking two are shaded: left of -1 a bad
deck is easy to improve and every agent does it, right of +3 nothing is left to
add and none can, and only in between does evaluating cards well pay. Levels
below -3 are dropped, being the tail of the distribution where the lines cross
arbitrarily.

Corpus pairing is enforced. ``forge-full`` and ``gen1`` appear only in the
v-forge corpora, ``gen3`` only in v-gen3, and gen-4 in both; measuring the same
agent in a different corpus shifts these numbers. Every gap in panel 3 is taken
against the gen-4 drafters of its own family. In panels 1 and 2 the gen-4 line is
the v-forge one, so gen-3's level sits beside it without being comparable to it.

Colours are the first four categorical slots of the reference palette, validated
on the adjacent pairlist in both modes (worst CVD dE 9.1 light / 8.4 dark,
normal-vision 22.9 / 19.8). Aqua and yellow fall below 3:1 on the light surface,
so every series is direct-labelled as well as being in the legend. A gap line
wears the hue of the opponent it measures, so a colour means one entity
throughout.

The charts are the gen-4 draft-agent record's
(``experiments/2026-08-09-draft-agent-gen4-online-grpo.md``).

Usage
-----
    G=models/draft/agent/gen4

    python scripts/plot_prefix_deck_value.py --view by-pick \\
        --out chart.svg --png chart.png \\
        --raw $G/lr1e-5_t2all_decay0.3-prefix-deck-scores.jsonl \\
        --raw-gen3 $G/lr1e-5_t2all_decay0.3-vgen3-prefix-deck-scores.jsonl
"""

from __future__ import annotations

import argparse
import math
import statistics as st
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from _lib.style import BG, BLUE, GREEN, INK, INK2, MUTED, ORANGE, RULE
from draft_corpus_common import PREFIX_AGENTS as ORDER
from draft_corpus_common import prefix_curves, read_prefix_scores

from sealed.domain.deck_search import NONLAND_DECK_SIZE as DECK

# entity -> (light, dark, slot). Colour follows the entity everywhere, including
# the gap panel, where a line wears the hue of the opponent it measures. The
# shared palette has one value per hue, so it serves both modes.
COLOR = {"forge-full": (BLUE, BLUE, 1),
         "gen1":       (ORANGE, ORANGE, 2),
         "gen4":       (GREEN, GREEN, 3),
         "gen3":       ("#eda100", "#c98500", 4)}
W, ML, MR = 940, 62, 130
MIN_BIN = 300          # a level bin below this is too thin to mean anything
# Below -3 the bins are the tail of the distribution: they clear MIN_BIN but the
# lines cross each other arbitrarily there, so the region carries no reading.
LEVEL_FLOOR = -3.0
# Shaded regimes. Neutral tints, not hues: a coloured band would read as a
# category and compete with the series. One step off the surface in each mode.
REGION_FILL = ("#f2f1ee", "#232320")
LEADER_GAP = 15        # the closest two end labels may sit, in px
DIRECT_LABELS = 4      # past this many series, direct labels are clutter


def curves(rows, agent_of, cap):
    """Mean level and step per ``(agent, t)`` over the picks the x-axis shows."""
    level, delta = prefix_curves(rows, agent_of)
    return ({k: st.fmean(v) for k, v in level.items() if v and k[1] <= cap},
            {k: st.fmean(v) for k, v in delta.items() if v and k[1] <= cap})


def step_by_level(rows, agent_of, picks: range, width=0.5):
    """Mean step over ``picks``, binned by the level the pick started from."""
    bins = defaultdict(list)
    for key, by_t in rows.items():
        a = agent_of[key]
        for t in picks:
            cur, prev = by_t.get(t), by_t.get(t - 1)
            if cur is None or prev is None:
                continue
            bins[(a, round(prev / width) * width)].append(cur - prev)
    return {k: st.fmean(v) for k, v in bins.items() if len(v) >= MIN_BIN}


def nice_ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10) * mag
    start = math.floor(lo / step) * step
    return [start + i * step for i in range(int((hi - lo) / step) + 3)
            if lo - step / 2 <= start + i * step <= hi + step / 2]


@dataclass(frozen=True)
class Series:
    """One line of a panel: the entity it plots, its css colour class and label."""

    key: str
    cls: str
    text: str


def agent_series(agent: str, text: str) -> Series:
    """The line of ``agent``, in the agent's colour slot."""
    return Series(agent, f"a{COLOR[agent][2]}", text)


@dataclass(frozen=True)
class Panel:
    """One panel: its heading, its points ``{(key, x): y}`` and its lines.

    ``zero`` darkens the zero gridline; ``base0`` anchors a magnitude panel at
    zero.
    """

    label: str
    data: dict
    series: list[Series]
    zero: bool
    base0: bool


@dataclass(frozen=True)
class Mark:
    """A dashed vertical line across every panel, named over the first."""

    x: float
    name: str


@dataclass(frozen=True)
class Region:
    """A shaded band from ``lo`` to ``hi`` (None: the plot's edge), labelled in
    the first panel by one line, or one per item of a list."""

    lo: float | None
    hi: float | None
    label: str | list[str] | None = None


@dataclass
class EndLabel:
    """A series' label in the right margin, ``y`` nudged off its neighbours."""

    y: float
    end_x: float
    slot: str
    text: str
    light: str
    end_y: float


def _default_palette() -> dict:
    return {f"a{n}": (lt, d) for lt, d, n in COLOR.values()}


def _default_legend() -> list:
    return [(f"a{COLOR[e][2]}", e) for e in ORDER]


@dataclass
class ChartSpec:
    """One chart: its panels, layout and labels.

    ``geom`` holds one ``(top, height)`` per panel. ``palette`` maps a css class
    to ``(light, dark)`` and ``legend`` is ``[(cls, text)]``; both default to
    the categorical agent palette.
    """

    panels: list[Panel]
    geom: list[tuple[int, int]]
    xdom: tuple
    xticks: list
    xlabel: str
    title: str
    subtitle: list[str]
    marks: list[Mark]
    palette: dict = field(default_factory=_default_palette)
    legend: list = field(default_factory=_default_legend)
    regions: tuple[Region, ...] = ()


def _y_range(panel: Panel) -> tuple[float, float]:
    """The panel's y-range: its data, padded by 8 %, except at a zero anchor."""
    vals = list(panel.data.values())
    lo, hi = min(vals), max(vals)
    if panel.base0:
        # A magnitude panel is anchored at zero: a floating baseline
        # exaggerates every difference drawn on it.
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = (hi - lo) * 0.08
    lo = lo if (panel.base0 and lo == 0.0) else lo - pad
    hi = hi if (panel.base0 and hi == 0.0) else hi + pad
    return lo, hi


@dataclass(frozen=True)
class YScale:
    """A panel's value -> pixel row."""

    top: float
    height: float
    lo: float
    hi: float

    def __call__(self, v: float) -> float:
        return self.top + self.height - (v - self.lo) / (self.hi - self.lo) * self.height

    def holds(self, y: float) -> bool:
        return self.top - 1 <= y <= self.top + self.height + 1


def _nudge(ends: list[EndLabel]) -> list[EndLabel]:
    """End labels in row order, each at least ``LEADER_GAP`` below the last."""
    ends.sort(key=lambda e: e.y)
    for prev, cur in zip(ends, ends[1:]):
        if cur.y - prev.y < LEADER_GAP:
            cur.y = prev.y + LEADER_GAP
    return ends


class SvgChart:
    """Renders a :class:`ChartSpec` as SVG text, one element per line."""

    def __init__(self, spec: ChartSpec) -> None:
        self.spec = spec
        self.height_total = spec.geom[-1][0] + spec.geom[-1][1] + 78
        self.plot_w = W - ML - MR
        self.x_lo, self.x_hi = spec.xdom
        self.out: list[str] = []

    def xs(self, v: float) -> float:
        return ML + (v - self.x_lo) / (self.x_hi - self.x_lo) * self.plot_w

    def add(self, line: str) -> None:
        self.out.append(line)

    def render(self) -> str:
        self._head()
        for pi, panel in enumerate(self.spec.panels):
            self._panel(pi, panel)
        self._x_axis()
        self._legend()
        return "\n".join(self.out)

    def _head(self) -> None:
        spec, h = self.spec, self.height_total
        self.add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" '
                 f'width="{W}" height="{h}" font-family="ui-sans-serif,system-ui,'
                 f'Segoe UI,Helvetica,Arial,sans-serif" role="img" aria-label="{spec.title}">')
        # Literal colours are the base so the chart survives a consumer that strips
        # <style> or cannot resolve var(); CSS only overrides them for dark mode.
        dark = "".join(f".s{c}{{stroke:{v[1]}}}.d{c}{{fill:{v[1]}}}"
                       for c, v in spec.palette.items())
        self.add("<style>"
                 ".ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
                 "@media (prefers-color-scheme:dark){"
                 ".bg{fill:#1a1a19}.t{fill:#ffffff}.t2{fill:#c3c2b7}.rule{stroke:#383835}"
                 ".reg{fill:" + REGION_FILL[1] + "}"
                 + dark + "}</style>")
        self.add(f'<rect class="bg" width="{W}" height="{h}" fill="{BG}"/>')
        self.add(f'<text x="{ML}" y="28" class="t" fill="{INK}" font-size="15" '
                 f'font-weight="600">{spec.title}</text>')
        for i, line in enumerate(spec.subtitle):
            self.add(f'<text x="{ML}" y="{48 + i * 15}" class="t2" fill="{INK2}" '
                     f'font-size="11.5">{line}</text>')

    def _panel(self, pi: int, panel: Panel) -> None:
        top, height = self.spec.geom[pi]
        ys = YScale(top, height, *_y_range(panel))
        for region in self.spec.regions:
            self._region(region, ys, first=pi == 0)
        self.add(f'<text x="{ML}" y="{top - 30}" class="t2" fill="{INK2}" font-size="12" '
                 f'font-weight="600">{panel.label}</text>')
        self._ticks(panel, ys)
        for mark in self.spec.marks:
            self._mark(mark, ys, first=pi == 0)
        ends = [end for series in panel.series
                if (end := self._series(series, panel.data, ys)) is not None]
        if len(panel.series) > DIRECT_LABELS:
            ends = []
        for end in _nudge(ends):
            self._end_label(end)

    def _region(self, region: Region, ys: YScale, *, first: bool) -> None:
        x0 = self.xs(max(region.lo, self.x_lo)) if region.lo is not None else ML
        x1 = self.xs(min(region.hi, self.x_hi)) if region.hi is not None else ML + self.plot_w
        self.add(f'<rect class="reg" x="{x0:.1f}" y="{ys.top}" width="{x1 - x0:.1f}" '
                 f'height="{ys.height}" fill="{REGION_FILL[0]}"/>')
        if region.label and first:
            # A narrow band cannot hold a long label on one line.
            label = region.label
            rows = label if isinstance(label, (list, tuple)) else [label]
            for li, text in enumerate(rows):
                self.add(f'<text x="{(x0 + x1) / 2:.1f}" y="{ys.top + 16 + li * 13}" '
                         f'fill="{MUTED}" font-size="10.5" text-anchor="middle">'
                         f'{text}</text>')

    def _ticks(self, panel: Panel, ys: YScale) -> None:
        for tick in nice_ticks(ys.lo, ys.hi):
            y = ys(tick)
            if not ys.holds(y):
                continue
            op = 0.9 if (panel.zero and abs(tick) < 1e-9) else 0.35
            self.add(f'<line x1="{ML}" y1="{y:.1f}" x2="{ML + self.plot_w}" y2="{y:.1f}" '
                     f'class="rule" stroke="{RULE}" stroke-width="1" opacity="{op}"/>')
            self.add(f'<text x="{ML - 8}" y="{y + 4:.1f}" fill="{MUTED}" font-size="11" '
                     f'text-anchor="end">{tick:+.1f}</text>')

    def _mark(self, mark: Mark, ys: YScale, *, first: bool) -> None:
        x = self.xs(mark.x)
        self.add(f'<line x1="{x:.1f}" y1="{ys.top}" x2="{x:.1f}" '
                 f'y2="{ys.top + ys.height}" stroke="{MUTED}" stroke-width="1" '
                 f'stroke-dasharray="3 3" opacity="0.7"/>')
        if first:
            self.add(f'<text x="{x:.1f}" y="{ys.top - 8}" fill="{MUTED}" '
                     f'font-size="10.5" text-anchor="middle">{mark.name}</text>')

    def _series(self, series: Series, data: dict, ys: YScale) -> EndLabel | None:
        """Draw one line with its hover points; its end label, if it has points."""
        points = [(x, y) for (k, x), y in data.items() if k == series.key]
        pts = sorted((self.xs(x), ys(y)) for x, y in points)
        if not pts:
            return None
        light, slot = self.spec.palette[series.cls][0], series.cls
        self.add('<path d="M' + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                 + f'" class="ln s{slot}" stroke="{light}"/>')
        for x, y in points:
            self.add(f'<circle cx="{self.xs(x):.1f}" cy="{ys(y):.1f}" r="6" '
                     f'fill="transparent"><title>{series.text} at {x:g}: {y:+.3f}</title>'
                     f'</circle>')
        return EndLabel(pts[-1][1], pts[-1][0], slot, series.text, light, pts[-1][1])

    def _end_label(self, end: EndLabel) -> None:
        # Series can end at different x. Park every label in the right
        # margin and run a hairline leader back to the line, so no label
        # lands on top of the plot.
        anchor = ML + self.plot_w
        if anchor - end.end_x > 6 or abs(end.y - end.end_y) > 1:
            self.add(f'<path d="M{end.end_x:.1f},{end.end_y:.1f} L{anchor:.1f},{end.y:.1f}" '
                     f'fill="none" stroke="{end.light}" stroke-width="1" opacity="0.45"/>')
        self.add(f'<circle cx="{anchor + 10:.1f}" cy="{end.y:.1f}" r="3.5" class="d{end.slot}" '
                 f'fill="{end.light}"/>')
        self.add(f'<text x="{anchor + 18:.1f}" y="{end.y + 4:.1f}" class="t" fill="{INK}" '
                 f'font-size="11.5">{end.text}</text>')

    def _x_axis(self) -> None:
        geom = self.spec.geom
        base = geom[-1][0] + geom[-1][1]
        self.add(f'<line x1="{ML}" y1="{base}" x2="{ML + self.plot_w}" y2="{base}" '
                 f'class="rule" stroke="{RULE}" stroke-width="1"/>')
        for tv, tl in self.spec.xticks:
            self.add(f'<text x="{self.xs(tv):.1f}" y="{base + 18}" fill="{MUTED}" '
                     f'font-size="11" text-anchor="middle">{tl}</text>')
        self.add(f'<text x="{ML + self.plot_w / 2:.1f}" y="{base + 38}" class="t2" '
                 f'fill="{INK2}" font-size="12" text-anchor="middle">{self.spec.xlabel}</text>')

    def _legend(self) -> None:
        lx = ML
        self.add(f'<g transform="translate(0,{self.height_total - 16})">')
        for cls, text in self.spec.legend:
            self.add(f'<circle cx="{lx + 4}" cy="-4" r="4" class="d{cls}" '
                     f'fill="{self.spec.palette[cls][0]}"/>')
            self.add(f'<text x="{lx + 14}" y="0" class="t2" fill="{INK2}" font-size="11.5">'
                     f'{text}</text>')
            lx += 30 + len(text) * 6.4
        self.add("</g></svg>")


def build(spec: ChartSpec) -> str:
    return SvgChart(spec).render()


@dataclass(frozen=True)
class ViewData:
    """The prefix scores a view reads: the v-forge and the v-gen3 corpora's
    ``(rows, agent_of)``, and the last pick the x-axis shows."""

    rows_f: dict
    ag_f: dict
    rows_g: dict
    ag_g: dict
    cap: int


def _gaps(lvl_f: dict, lvl_g: dict, cap: int) -> dict:
    """gen-4's lead over each reference at each pick, within the reference's corpus."""
    gap = {}
    for t in range(1, cap + 1):
        for opp, src in (("forge-full", lvl_f), ("gen1", lvl_f), ("gen3", lvl_g)):
            if ("gen4", t) in src and (opp, t) in src:
                gap[(opp, t)] = src[("gen4", t)] - src[(opp, t)]
    return gap


def _with_gen3(own: dict, other: dict) -> dict:
    """``own``, plus the gen3 points of ``other``."""
    merged = dict(own)
    merged.update({k: v for k, v in other.items() if k[0] == "gen3"})
    return merged


def view_by_pick(view: ViewData) -> ChartSpec:
    lvl_f, step_f = curves(view.rows_f, view.ag_f, view.cap)
    lvl_g, step_g = curves(view.rows_g, view.ag_g, view.cap) if view.rows_g else ({}, {})
    four = [agent_series(a, a) for a in ORDER]
    gaps = [agent_series(a, f"vs {a}") for a in ("forge-full", "gen1", "gen3")]
    panels = [Panel("deck score", _with_gen3(lvl_f, lvl_g), four, False, False),
              Panel("gain from the pick", _with_gen3(step_f, step_g), four, True, False),
              Panel("gen-4's lead over each reference", _gaps(lvl_f, lvl_g, view.cap), gaps,
                    True, True)]
    ticks = [(t, str(t)) for t in (1, 5, 10, 15, 20, 25, 30, 35, 40, 45) if t <= view.cap]
    return ChartSpec(panels, [(98, 250), (416, 144), (682, 152)], (1, view.cap), ticks,
                     "picks taken", "The deck the builder makes from the first t picks", [],
                     [Mark(16, "pack 2"), Mark(DECK, "deck size"), Mark(31, "pack 3")])


def _tagged(f: dict, g: dict) -> dict:
    """The two corpora's per-drafter dicts in one, each key prefixed by its corpus."""
    return {**{("vf",) + k: v for k, v in f.items()},
            **{("g3",) + k: v for k, v in g.items()}}


def _half_ticks(lo_x: float, hi_x: float) -> list[tuple[float, str]]:
    """A tick at every whole level between ``lo_x`` and ``hi_x``."""
    halves = range(int(lo_x * 2), int(hi_x * 2) + 1)
    return [(v / 2, f"{v / 2:+.0f}") for v in halves if v % 2 == 0]


def view_by_level(view: ViewData) -> ChartSpec:
    """One panel: the mean step against the level the pick started from.

    Picks 24-45 pooled. Below deck size the pool is the deck, so a level bin
    there would mix drafters holding different numbers of cards and the step would
    be dominated by set size rather than by the card.
    """
    steps = step_by_level(_tagged(view.rows_f, view.rows_g), _tagged(view.ag_f, view.ag_g),
                          range(DECK + 1, view.cap + 1))
    data = {k: v for k, v in steps.items() if k[1] >= LEVEL_FLOOR}
    lo_x = min(x for _a, x in data)
    hi_x = max(x for _a, x in data)
    series = [agent_series(a, a) for a in ORDER]
    return ChartSpec([Panel("", data, series, True, True)], [(104, 420)],
                     (lo_x - 0.25, hi_x + 0.25), _half_ticks(lo_x, hi_x),
                     "deck score before the pick",
                     "Mean gain from one pick, by the deck score before it", [], [],
                     regions=(Region(None, -1.0), Region(3.0, None)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, action="append", required=True)
    ap.add_argument("--raw-gen3", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--png", type=Path)
    ap.add_argument("--view", choices=("by-pick", "by-level"), default="by-pick")
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--max-picks", type=int, default=45)
    args = ap.parse_args()

    rows_f, ag_f = read_prefix_scores(args.raw)
    rows_g, ag_g = read_prefix_scores(args.raw_gen3)
    fn = view_by_pick if args.view == "by-pick" else view_by_level
    args.out.write_text(build(fn(ViewData(rows_f, ag_f, rows_g, ag_g, args.max_picks))),
                        encoding="utf-8")
    print(f"wrote {args.out}  ({len(rows_f)} v-forge + {len(rows_g)} v-gen3 drafters)")
    if args.png:
        import cairosvg
        # Rasterise on the light surface: a PNG carries no media query, so the
        # dark-mode rules in the SVG cannot apply to it.
        cairosvg.svg2png(url=str(args.out), write_to=str(args.png),
                         scale=args.scale, background_color=BG)
        print(f"wrote {args.png}")


if __name__ == "__main__":
    main()
