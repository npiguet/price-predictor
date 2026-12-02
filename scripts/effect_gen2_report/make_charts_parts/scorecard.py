"""The scorecard: measure × checkpoint, coloured by the distance toward the rule.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import WIDTH_COLOUR, save

from make_charts_parts.cells import HeaderStyle, HeatCell, HeatRowStyle, column_headers, heat_row
from make_charts_parts.checkpoints import gen2_checkpoints, stage_of
from make_charts_parts.data import (
    WRONG_STEP_CHECKPOINT,
    csv,
    grid_errors,
    number_word,
    on_rule,
    ping_predictions,
    probe_mean,
    share_at_old_target,
)
from make_charts_parts.strips import grouped_positions, width_groups
from make_charts_parts.style import BETTER_CMAP, INK, INK_SOFT


def scorecard_measures() -> pd.DataFrame:
    """One row per checkpoint, one column per game-relevant measure, as the records define them."""
    ck = csv("checkpoints.csv").set_index("checkpoint")
    out = pd.DataFrame(index=ck.index)
    out["card_disjoint"] = ck.card_disjoint
    out["game_disjoint"] = ck.game_disjoint
    out["probe_mean"] = probe_mean()
    out["grid_error"] = grid_errors(csv("damage_grids.csv"))
    sweeps = csv("sweeps.csv")
    dmg = sweeps[sweeps.sweep == "damage_spell"]
    out["sweep_on_rule"] = dmg.groupby("checkpoint").apply(lambda d: float(on_rule(d)))
    out["ping_death"] = ping_predictions().median(axis=1)
    g2 = csv("gate2.csv")
    varying = g2[g2.keyword.isin(["first_strike", "deathtouch", "infect", "double_strike"])]
    # A mean over a checkpoint's other keywords alone would not be comparable.
    varying = varying[varying.checkpoint != WRONG_STEP_CHECKPOINT]
    out["gate2_varying"] = varying.groupby("checkpoint").agreement_pct.mean()
    ev = csv("evasion_ranking.csv")
    out["evasion_auc"] = ev[ev.attacker_keyword == "all rows"].set_index("checkpoint").auc
    pips = csv("colour_pips_ranking.csv")
    out["colour_auc"] = pips[pips["items"].str.startswith("colours only")].set_index(
        "checkpoint").auc
    board = sweeps[sweeps.sweep == "board_size"]
    out["board_slope"] = board.groupby("checkpoint").apply(
        lambda d: np.polyfit(d.value, d.prediction, 1)[0])
    za = csv("zone_amounts.csv")
    counts = np.arange(1, 7)
    centred = counts - counts.mean()
    slopes = za[[f"amount_{k}" for k in counts]].astype(float).to_numpy() @ centred / (
        centred @ centred)
    out["zone_slope"] = pd.Series(slopes, index=za.checkpoint).groupby(level=0).mean()
    who = csv("zone_who.csv")
    out["retarget_stays"] = share_at_old_target(who, "after").groupby(who.checkpoint).mean()
    flips = csv("target_flips.csv")
    control = flips[flips.flip == "to the opponent"].set_index("checkpoint")
    out["control_flip"] = control.predicted_legal_before - control.predicted_legal_after
    return out


@dataclass(frozen=True)
class Measure:
    """One row of the scorecard: its column of ``scorecard_measures``, label, sense and
    value format, and its distance toward the rule if it has one."""

    key: str
    label: str
    direction: int  # +1 if higher is better
    fmt: str  # a format string, or "check"
    #: ``(value with no knowledge, the rule's value)``; None scales the row within itself.
    scale: tuple[float, float] | None = None


#: (group, its measures). A blind predictor's AUC is 0.5, its gate-2 agreement 50%, its
#: death grid off by 0.5 everywhere (it says one half), its counts flat and its retargeted
#: share all at the old target. The two losses have no rule and are scaled within their row.
SCORECARD_ROWS = [
    ("Validation loss", [
        Measure("card_disjoint", "card-disjoint loss (texts never trained on)", -1, "{:.2f}"),
        Measure("game_disjoint", "game-disjoint loss (trained texts, new games)", -1, "{:.2f}"),
    ]),
    ("Knowledge probes", [
        Measure("probe_mean", "probe mean: model's own answer, 8 questions, AUC", +1, "{:.3f}",
                (0.5, 1.0)),
    ]),
    ("Damage against toughness", [
        Measure("grid_error", "damage grid: mean error against the rule", -1, "{:.3f}",
                (0.5, 0.0)),
        Measure("sweep_on_rule", "damage sweep: every point on the rule's side", +1, "check",
                (0, 1)),
        Measure("ping_death", "activated 1-damage ping: predicted death at toughness 1", +1,
                "{:.2f}", (0.0, 1.0)),
    ]),
    ("Combat", [
        Measure("gate2_varying", "gate 2 agreement, %: first strike, double strike, "
                "deathtouch, infect", +1, "{:.0f}", (50, 100)),
    ]),
    ("Blocking, targeting, mana", [
        Measure("evasion_auc", "evasion: allowed blocks ranked over forbidden, AUC", +1,
                "{:.2f}", (0.5, 1.0)),
        Measure("control_flip", "\"you control\" target handed over: drop in predicted "
                "legality", +1, "{:.2f}", (0.0, 1.0)),
        Measure("colour_auc", "colour: right-colour lands ranked over wrong-colour, AUC", +1,
                "{:.2f}", (0.5, 1.0)),
    ]),
    ("Counting", [
        Measure("board_slope", "sweeper: predicted deaths per creature added (rule: 1)", +1,
                "{:.2f}", (0.0, 1.0)),
        Measure("zone_slope", "draw, discard, mill: predicted cards per NumCards$ (rule: 1)",
                +1, "{:.2f}", (0.0, 1.0)),
        Measure("retarget_stays", "draw, discard, mill retargeted: share left at the old "
                "target (rule: 0)", -1, "{:.2f}", (1.0, 0.0)),
    ]),
]
#: The last row: each checkpoint's mean distance toward the rule.
TOWARD_RULE = Measure("toward_rule", "mean distance toward the rule, rows below the losses "
                      "(1 = the rule)", +1, "{:.2f}")


def level_of(measure: Measure, series: pd.Series) -> pd.Series:
    """Each value's share of the way from a blind predictor to the rule, 0 to 1; a row with
    no rule runs from its worst to its best."""
    if measure.scale is not None:
        blind, rule = measure.scale
        return ((series - blind) / (rule - blind)).clip(0, 1)
    if measure is TOWARD_RULE:
        return series
    good = measure.direction * series
    return (good - good.min()) / max(good.max() - good.min(), 1e-9)


def scorecard_layout(data: pd.DataFrame) -> tuple[list, float]:
    """``(y, "group" | "measure", payload)`` per line of the card, and the y below the last."""
    layout, y = [], 0.0
    for group, rows in SCORECARD_ROWS:
        rows = [r for r in rows if r.key in data.columns]
        if not rows:
            continue
        layout.append((y, "group", group))
        y += 0.75
        for row in rows:
            layout.append((y, "measure", row))
            y += 1
        y += 0.2
    layout.append((y + 0.15, "measure", TOWARD_RULE))
    return layout, y + 1.15


def scorecard_row_cells(row: pd.Series, measure: Measure, names: list[str]) -> list:
    """The cells of one measure over ``names``; bold marks each that prints as the best."""
    def shown(v: float) -> str:
        text = ("✓" if v >= 0.5 else "✗") if measure.fmt == "check" else measure.fmt.format(v)
        return text[1:] if measure.fmt == "{:.3f}" and text.startswith("0") else text

    level = level_of(measure, row)
    top_value = row.max() if measure.direction > 0 else row.min()
    return [None if pd.isna(row.loc[name]) else HeatCell(
        BETTER_CMAP(0.04 + 0.86 * level.loc[name]), shown(row.loc[name]),
        level.loc[name] > 0.55,
        bold=shown(row.loc[name]) == shown(top_value) and measure.fmt != "check")
        for name in names]


@dataclass
class Card:
    """The scorecard's values over its columns, and each column's mean distance toward the
    rule."""

    values: pd.DataFrame
    columns: list  # (width, checkpoint, label)
    names: list[str] = dataclass_field(init=False)
    xs: list[float] = dataclass_field(init=False)
    toward_rule: pd.Series = dataclass_field(init=False)

    def __post_init__(self) -> None:
        self.names = [name for _, name, _ in self.columns]
        self.values = self.values.loc[self.names]
        self.xs = grouped_positions(self.widths(), 0.35)
        self.toward_rule = pd.DataFrame(
            {m.key: level_of(m, self.values[m.key]) for _, group in SCORECARD_ROWS
             for m in group if m.key in self.values.columns and m.scale is not None}
        ).mean(axis=1)

    def widths(self) -> list[int]:
        return [width for width, _, _ in self.columns]


#: The cells of the scorecard: a "–" in a cell not measured.
CARD_CELLS = HeatRowStyle(8.2, 1.1, "#e6e6e6", 0.6, missing_glyph="–")


def draw_measure_row(ax, yy: float, measure: Measure, card: Card) -> set[str]:
    """One measure's cells and label; returns the checkpoints it prints as the best."""
    row = card.toward_rule if measure is TOWARD_RULE else card.values[measure.key]
    cells = scorecard_row_cells(row, measure, card.names)
    heat_row(ax, yy, zip(card.xs, cells), CARD_CELLS)
    arrow = "▼" if measure.direction < 0 else "▲"
    ax.text(-0.75, yy, f"{measure.label}  {arrow}", ha="right", va="center", fontsize=8.2,
            color=INK, fontweight="bold" if measure is TOWARD_RULE else "normal")
    if measure is TOWARD_RULE or measure.fmt == "check":
        return set()
    return {name for name, cell in zip(card.names, cells) if cell and cell.bold}


def draw_card_rows(ax, layout: list, card: Card) -> set[str]:
    """Every group title and measure row; returns the checkpoints that top any row."""
    leaders = set()
    for yy, kind, payload in layout:
        if kind == "group":
            ax.text(-0.75, yy + 0.05, payload, ha="right", va="center", fontsize=8.8,
                    fontweight="bold", color=INK)
        else:
            leaders |= draw_measure_row(ax, yy, payload, card)
    return leaders


def draw_card_header(ax, card: Card, top: float) -> None:
    """Over the columns, each checkpoint's marker and name, and each width's bracket."""
    column_headers(ax, zip([(name, label) for _, name, label in card.columns], card.xs),
                   HeaderStyle(top - 0.85, top - 0.35, 6, 8.2))
    for width, members in width_groups(card.widths(), card.xs):
        colour = WIDTH_COLOUR[width]
        ax.plot([min(members) - 0.4, max(members) + 0.4], [top - 5.6] * 2, color=colour,
                lw=2, clip_on=False)
        ax.text(np.mean(members), top - 5.8, f"e width {width}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=colour)


def card_texts(fig, ax, card: Card, leaders: set[str]) -> None:
    """The headline, counted from the card, and the colour key below it."""
    top = -0.55
    arms = [name for name in card.names if stage_of(name) in ("none", "arm")]
    last = card.toward_rule.nsmallest(len(arms)).index
    ax.annotate(f"No checkpoint leads everywhere: {number_word(len(leaders))} different "
                "checkpoints top a row; the 256-wide continuations come closest to the rule "
                f"overall,\nand {number_word(len(set(arms) & set(last)))} of the "
                f"{number_word(len(arms))} arms come last",
                (0.01, top - 7.0), xycoords=("figure fraction", "data"), ha="left",
                va="bottom", fontsize=11, color=INK, annotation_clip=False)
    fig.text(0.01, 0.005, "Colour: the share of the way from a blind predictor (AUC 0.5, "
             "agreement 50%, a flat count, a constant one half) to the rule, darker = closer; "
             "the two losses, which have no rule,\nrun from the row's worst to its best. "
             "▲ higher is better, ▼ lower is better; bold = prints the same as the row's best. "
             "– : not measured.", fontsize=7.8, color=INK_SOFT)


def scorecard() -> None:
    """Measure × checkpoint, each cell coloured by how far it goes from a blind predictor
    toward the rule (darker is closer to the rule).

    A rank colouring would give a row whose checkpoints differ by noise the same contrast
    as one where they differ by half the scale; the distance toward the rule keeps a row
    where every checkpoint sits near chance pale. The two losses have no rule and are
    coloured from the row's worst to its best. The last row is each checkpoint's mean
    distance toward the rule over the rows that have one. Bold marks every cell that
    prints the same as the row's best. ``e64 (earlier inputs)`` scored first and double
    strike on the wrong damage step, so it has no gate-2 cell.
    """
    data = scorecard_measures()
    card = Card(data, gen2_checkpoints(data.index))
    layout, y = scorecard_layout(data)
    fig, ax = plt.subplots(figsize=(12.6, 0.3 * y + 1.6))
    fig.subplots_adjust(left=0.33, right=0.995, top=0.8, bottom=0.04)
    leaders = draw_card_rows(ax, layout, card)
    top = -0.55
    draw_card_header(ax, card, top)
    ax.set_xlim(-0.55, card.xs[-1] + 0.55)
    ax.set_ylim(y - 0.4, top)
    ax.axis("off")
    card_texts(fig, ax, card, leaders)
    save(fig, "scorecard")
