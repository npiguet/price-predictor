"""Zone changes: where a moved card goes, how many cards and to whom.

Its figures are drawn for the knowledge-probes record; their titles state that record's
findings.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import WIDTH_OF
from matplotlib.lines import Line2D

from make_charts_parts.blocking import FEW
from make_charts_parts.checkpoints import gen2, present, run_line, run_of, stage_of
from make_charts_parts.data import by_checkpoint, csv, share_at_old_target
from make_charts_parts.legend import stage_handles
from make_charts_parts.strips import (
    Callout,
    StripChart,
    StripPanel,
    StripRow,
    callout,
    strip_chart,
)
from make_charts_parts.style import INK, INK_SOFT, NO_COPIES_GRAY, STAGE_LINE

ZONE_NAMES = {"died": "graveyard", "exiled": "exile", "to_hand": "hand",
              "library_top": "library", "blinked": "battlefield", "countered": "countered"}


def outcome_zone(outcome: str) -> str:
    return ZONE_NAMES.get(outcome, outcome)


def wrong_destination(wrong: pd.Series, few: bool, shown: int):
    """``extra(ax, y)`` naming the most common wrong destination of a row, right of the axes."""
    def draw(ax, y) -> None:
        if wrong.empty:
            return
        top = wrong.value_counts()
        where = ZONE_NAMES.get(top.index[0], top.index[0])
        ax.text(1.02, y, f"→ {where} (on {top.iloc[0]} of {shown})",
                transform=ax.get_yaxis_transform(), fontsize=8, va="center",
                color=GRAY if few else INK)
    return draw


def zone_dividers(keys: list[tuple[str, str]]):
    """``finish(ax)``: the wrong-destination column's head and a line between source zones."""
    def draw(ax) -> None:
        ax.text(1.02, len(keys) - 0.45, "most common wrong\ndestination", fontsize=8,
                transform=ax.get_yaxis_transform(), va="bottom", fontweight="bold")
        for boundary in range(1, len(keys)):
            if keys[boundary][0] != keys[boundary - 1][0]:
                ax.axhline(len(keys) - boundary - 0.5, color=INK_SOFT, lw=0.8)
        ax.axvline(1, color="black", lw=1.2)
    return draw


def zone_outcome_row(z: pd.DataFrame, key: tuple[str, str], size: int,
                     names: list[str]) -> StripRow:
    """The row of one move from a zone to an outcome, ``size`` cards."""
    zone, outcome = key
    d = by_checkpoint(z[(z.zone_before == zone) & (z.outcome == outcome)])
    few = size < FEW
    wrong = d.loc[present(names, d.index), "predicted_instead"].dropna()
    label = f"{zone} → " + ("battlefield, a blink" if zone == outcome_zone(outcome) else
                            outcome_zone(outcome)) + f" ({size} cards)"
    return StripRow(label, d.top_right, muted=few, tick_colour=GRAY if few else INK,
                    extra=wrong_destination(wrong, few, len(names)))


def zone_outcomes() -> None:
    """How often the most probable destination of a moved card is the right one."""
    z = csv("zone_outcomes.csv")
    names = gen2(z.checkpoint)
    sizes = z.groupby(["zone_before", "outcome"]).cards.max()
    sizes = sizes[sizes >= 9]
    order = {"battlefield": 0, "graveyard": 1, "hand": 2}
    keys = sorted(sizes.index, key=lambda k: (order.get(k[0], 9), -sizes[k]))
    rows = [zone_outcome_row(z, key, sizes[key], names) for key in keys]
    strip_chart(StripPanel(rows, names, xlim=(0, 1.015), finish=zone_dividers(keys)),
                StripChart("zone-outcomes", (11.6, 6.0),
                           "share of moved cards whose most probable destination is the right "
                           "one (staying put excluded)",
                           "Where does the model send a card the resolution moved? Grey rows: "
                           f"fewer than {FEW} cards", legend_anchor=(1.2, 1.0)))


AMOUNTS = list(range(1, 7))
AMOUNT_COLUMNS = [f"amount_{k}" for k in AMOUNTS]
#: The checkpoint named on each effect's panel, and its callout.
AMOUNT_CALLOUTS = {"Discard": Callout("e64 (earlier inputs)", -10, 22, "right"),
                   "Mill": Callout("A256 best", 10, 0, "left", "A256 best = last")}


def stage_medians(ax, d: pd.DataFrame, names: list[str]) -> None:
    """Each stage's median curve over its checkpoints, bold, in the stage's line style."""
    for kind in ("none", "arm", "A", "B"):
        members = [n for n in names if n in d.index and stage_of(n) == kind]
        if members:
            ax.plot(AMOUNTS, d.loc[members, AMOUNT_COLUMNS].median().values, zorder=4,
                    color=NO_COPIES_GRAY if kind == "none" else INK,
                    ls=STAGE_LINE.get(kind, "-"), lw=2.4)


def amount_panel(ax, api: str, d: pd.DataFrame, names: list[str]) -> None:
    """One effect's panel: a faint curve per checkpoint, the stage medians, the script's
    number and the effect's callout."""
    for name in names:
        if name in d.index:
            ax.plot(AMOUNTS, [d.loc[name, c] for c in AMOUNT_COLUMNS], **run_line(name),
                    alpha=0.35)
    stage_medians(ax, d, names)
    ax.plot(AMOUNTS, AMOUNTS, color="black", lw=1.2)
    ax.text(4.95, 5.85, "the script's\nnumber", fontsize=8, ha="right", va="top")
    spec = AMOUNT_CALLOUTS.get(api)
    if spec and spec.checkpoint in d.index:
        callout(ax, (6, d.loc[spec.checkpoint, "amount_6"]), spec)
    n = int(d.records.max()) if not d.empty else 0
    ax.set_title(f"{api}, {n} records")
    ax.set_xlabel("NumCards$ written into the script")
    ax.set_xticks(AMOUNTS)


def amount_handles(names: list[str]) -> list:
    """A faint line per width, a bold one per stage's median, and the arms without copies."""
    widths = sorted({WIDTH_OF[run_of(n)] for n in names if stage_of(n) != "none"})
    handles = [Line2D([], [], color=WIDTH_COLOUR[w], lw=1.5, alpha=0.5,
                      label=f"{w}-wide e, one checkpoint") for w in widths]
    handles += stage_handles(lambda s: dict(color=INK, ls=STAGE_LINE[s], lw=2.4),
                             label="median, {}")
    handles.append(Line2D([], [], color=NO_COPIES_GRAY, lw=2.4,
                          label="median, arms without copies"))
    return handles


def zone_amounts() -> None:
    """Predicted cards at the affected player as the script's NumCards$ is set 1 to 6.

    Seventeen curves per panel tangle, so each checkpoint's curve is drawn faint and each
    stage's median over its checkpoints bold, in the stage's line style.
    """
    a = csv("zone_amounts.csv")
    names = gen2(a.checkpoint)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), sharey=True)
    for ax, api in zip(axes, ("Draw", "Discard", "Mill")):
        amount_panel(ax, api, by_checkpoint(a[a.api == api]), names)
    axes[0].set_ylabel("predicted cards at the affected player")
    fig.legend(handles=amount_handles(names), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
    fig.suptitle("Does the predicted count follow the number in the script? Faint: one curve "
                 "per checkpoint; bold: each stage's median", x=0.01, ha="left", y=1.0)
    save(fig, "zone-amounts")


def zone_who() -> None:
    """Share of the predicted cards still at the originally targeted player after retargeting."""
    w = csv("zone_who.csv")
    names = gen2(w.checkpoint)
    apis = [api for api in ("Draw", "Discard", "Mill") if api in set(w.api)]
    n = w.groupby("api").records.max()
    callouts = {"Discard": (Callout("e128-lethality", -14, 14, "right"),
                            Callout("B64 last", 12, -6)),
                "Mill": (Callout("e128-lethality", -14, -16, "right"),
                         Callout("B256 last", 12, -6))}
    rows, before_all = [], []
    for api in apis:
        d = by_checkpoint(w[w.api == api])
        before = share_at_old_target(d, "before")
        before_all.append(before[present(names, before.index)].median())
        rows.append(StripRow(f"{api}\n{n[api]} records",
                             share_at_old_target(d, "after"),
                             callouts=callouts.get(api, ())))
    strip_chart(StripPanel(rows, names, refs=((0, "the rule"),), xlim=(-0.03, 1.0)),
                StripChart("zone-who", (10.2, 3.8),
                           "after the target is handed to the other player: share of the "
                           "predicted cards still at the originally targeted player",
                           "Does the effect follow the player target? Before the flip the "
                           f"targeted player holds {min(before_all):.0%} to "
                           f"{max(before_all):.0%} of the predicted cards (median per effect)",
                           title_style=dict(fontsize=10), legend_anchor=(1.01, 1.05)))
