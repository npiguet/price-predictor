"""The scorecard: measure × checkpoint, coloured by the distance toward the rule."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import WIDTH_COLOUR, save

from make_charts_parts.cells import HeatCell, column_headers, heat_row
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


#: (group, [(measure, label, +1 if higher is better, value format)])
SCORECARD_ROWS = [
    ("Validation loss", [
        ("card_disjoint", "card-disjoint loss (texts never trained on)", -1, "{:.2f}"),
        ("game_disjoint", "game-disjoint loss (trained texts, new games)", -1, "{:.2f}"),
    ]),
    ("Knowledge probes", [
        ("probe_mean", "probe mean: model's own answer, 8 questions, AUC", +1, "{:.3f}"),
    ]),
    ("Damage against toughness", [
        ("grid_error", "damage grid: mean error against the rule", -1, "{:.3f}"),
        ("sweep_on_rule", "damage sweep: every point on the rule's side", +1, "check"),
        ("ping_death", "activated 1-damage ping: predicted death at toughness 1", +1,
         "{:.2f}"),
    ]),
    ("Combat", [
        ("gate2_varying", "gate 2 agreement, %: first strike, double strike, deathtouch, "
         "infect", +1, "{:.0f}"),
    ]),
    ("Blocking, targeting, mana", [
        ("evasion_auc", "evasion: allowed blocks ranked over forbidden, AUC", +1, "{:.2f}"),
        ("control_flip", "\"you control\" target handed over: drop in predicted legality",
         +1, "{:.2f}"),
        ("colour_auc", "colour: right-colour lands ranked over wrong-colour, AUC", +1,
         "{:.2f}"),
    ]),
    ("Counting", [
        ("board_slope", "sweeper: predicted deaths per creature added (rule: 1)", +1,
         "{:.2f}"),
        ("zone_slope", "draw, discard, mill: predicted cards per NumCards$ (rule: 1)", +1,
         "{:.2f}"),
        ("retarget_stays", "draw, discard, mill retargeted: share left at the old target "
         "(rule: 0)", -1, "{:.2f}"),
    ]),
]

#: Each measure's distance toward the rule: (value with no knowledge, the rule's value).
#: A blind predictor's AUC is 0.5, its gate-2 agreement 50%, its death grid off by 0.5
#: everywhere (it says one half), its counts flat and its retargeted share all at the old
#: target. The two losses have no rule and are scaled within their row.
SCORECARD_SCALE = {"probe_mean": (0.5, 1.0), "grid_error": (0.5, 0.0), "sweep_on_rule": (0, 1),
                   "ping_death": (0.0, 1.0), "gate2_varying": (50, 100),
                   "evasion_auc": (0.5, 1.0), "control_flip": (0.0, 1.0),
                   "colour_auc": (0.5, 1.0), "board_slope": (0.0, 1.0),
                   "zone_slope": (0.0, 1.0), "retarget_stays": (1.0, 0.0)}


def level_of(key: str, series: pd.Series, direction: int) -> pd.Series:
    """Each value's share of the way from a blind predictor to the rule, 0 to 1; a row with
    no rule runs from its worst to its best."""
    if key in SCORECARD_SCALE:
        blind, rule = SCORECARD_SCALE[key]
        return ((series - blind) / (rule - blind)).clip(0, 1)
    if key == "toward_rule":
        return series
    good = direction * series
    return (good - good.min()) / max(good.max() - good.min(), 1e-9)


def scorecard_layout(data: pd.DataFrame) -> tuple[list, float]:
    """``(y, "group" | "measure", payload)`` per line of the card, and the y below the last."""
    layout, y = [], 0.0
    for group, rows in SCORECARD_ROWS:
        rows = [r for r in rows if r[0] in data.columns]
        if not rows:
            continue
        layout.append((y, "group", group))
        y += 0.75
        for row in rows:
            layout.append((y, "measure", row))
            y += 1
        y += 0.2
    layout.append((y + 0.15, "measure", ("toward_rule", "mean distance toward the rule, rows "
                                                        "below the losses (1 = the rule)", +1,
                                         "{:.2f}")))
    return layout, y + 1.15


def scorecard_row_cells(row: pd.Series, level: pd.Series, direction: int, fmt: str,
                        names: list[str]) -> list[HeatCell | None]:
    """The cells of one measure over ``names``; bold marks each that prints as the best."""
    def shown(v: float) -> str:
        text = ("✓" if v >= 0.5 else "✗") if fmt == "check" else fmt.format(v)
        return text[1:] if fmt == "{:.3f}" and text.startswith("0") else text

    top_value = row.max() if direction > 0 else row.min()
    return [None if pd.isna(row.loc[name]) else HeatCell(
        BETTER_CMAP(0.04 + 0.86 * level.loc[name]), shown(row.loc[name]),
        level.loc[name] > 0.55,
        bold=shown(row.loc[name]) == shown(top_value) and fmt != "check") for name in names]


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
    columns = gen2_checkpoints(data.index)
    names = [name for _, name, _ in columns]
    measures = [m for _, group in SCORECARD_ROWS for m in group if m[0] in data.columns]
    values = data.loc[names]
    toward_rule = pd.DataFrame({key: level_of(key, values[key], d)
                                for key, _, d, _ in measures if key in SCORECARD_SCALE})
    toward_rule = toward_rule.mean(axis=1)
    widths = [width for width, _, _ in columns]
    xs = grouped_positions(widths, 0.35)
    layout, y = scorecard_layout(data)
    fig, ax = plt.subplots(figsize=(12.6, 0.3 * y + 1.6))
    fig.subplots_adjust(left=0.33, right=0.995, top=0.8, bottom=0.04)
    leaders = set()
    for yy, kind, payload in layout:
        if kind == "group":
            ax.text(-0.75, yy + 0.05, payload, ha="right", va="center", fontsize=8.8,
                    fontweight="bold", color=INK)
            continue
        key, label, direction, fmt = payload
        row = toward_rule if key == "toward_rule" else values[key]
        cells = scorecard_row_cells(row, level_of(key, row, direction), direction, fmt, names)
        heat_row(ax, yy, xs, cells, 8.2, 1.1, "#e6e6e6", 0.6, missing_glyph="–")
        if key != "toward_rule" and fmt != "check":
            leaders |= {name for name, cell in zip(names, cells) if cell and cell.bold}
        arrow = "▼" if direction < 0 else "▲"
        ax.text(-0.75, yy, f"{label}  {arrow}", ha="right", va="center", fontsize=8.2,
                color=INK, fontweight="bold" if key == "toward_rule" else "normal")
    top = -0.55
    column_headers(ax, [(name, label) for _, name, label in columns], xs, top - 0.85,
                   top - 0.35, 6, 8.2)
    for width, members in width_groups(widths, xs):
        colour = WIDTH_COLOUR[width]
        ax.plot([min(members) - 0.4, max(members) + 0.4], [top - 5.6] * 2, color=colour,
                lw=2, clip_on=False)
        ax.text(np.mean(members), top - 5.8, f"e width {width}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=colour)
    ax.set_xlim(-0.55, xs[-1] + 0.55)
    ax.set_ylim(y - 0.4, top)
    ax.axis("off")
    arms = [name for name in names if stage_of(name) in ("none", "arm")]
    last = toward_rule.nsmallest(len(arms)).index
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
    save(fig, "scorecard")
