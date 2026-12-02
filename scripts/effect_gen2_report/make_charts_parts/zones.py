"""Zone changes: where a moved card goes, how many cards and to whom."""

from __future__ import annotations

import matplotlib.pyplot as plt
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import WIDTH_OF
from matplotlib.lines import Line2D

from make_charts_parts.blocking import FEW
from make_charts_parts.checkpoints import gen2, present, run_line, run_of, stage_of
from make_charts_parts.data import by_checkpoint, csv, share_at_old_target
from make_charts_parts.legend import stage_handles
from make_charts_parts.strips import Callout, StripPanel, StripRow, callout, strip_chart
from make_charts_parts.style import INK, INK_SOFT, NO_COPIES_GRAY, STAGE_LINE

ZONE_NAMES = {"died": "graveyard", "exiled": "exile", "to_hand": "hand",
              "library_top": "library", "blinked": "battlefield", "countered": "countered"}


def outcome_zone(outcome: str) -> str:
    return ZONE_NAMES.get(outcome, outcome)


def zone_outcomes() -> None:
    """How often the most probable destination of a moved card is the right one."""
    z = csv("zone_outcomes.csv")
    names = gen2(z.checkpoint)
    sizes = z.groupby(["zone_before", "outcome"]).cards.max()
    sizes = sizes[sizes >= 9]
    order = {"battlefield": 0, "graveyard": 1, "hand": 2}
    keys = sorted(sizes.index, key=lambda k: (order.get(k[0], 9), -sizes[k]))
    rows = []
    for zone, outcome in keys:
        d = by_checkpoint(z[(z.zone_before == zone) & (z.outcome == outcome)])
        few = sizes[(zone, outcome)] < FEW
        wrong = d.loc[present(names, d.index), "predicted_instead"].dropna()

        def wrong_destination(ax, y, wrong=wrong, few=few):
            if wrong.empty:
                return
            top = wrong.value_counts()
            where = ZONE_NAMES.get(top.index[0], top.index[0])
            ax.text(1.02, y, f"→ {where} (on {top.iloc[0]} of {len(names)})",
                    transform=ax.get_yaxis_transform(), fontsize=8, va="center",
                    color=GRAY if few else INK)

        label = f"{zone} → " + ("battlefield, a blink" if zone == outcome_zone(outcome) else
                                outcome_zone(outcome)) + f" ({sizes[(zone, outcome)]} cards)"
        rows.append(StripRow(label, d.top_right, muted=few, tick_colour=GRAY if few else INK,
                             extra=wrong_destination))

    def dividers(ax) -> None:
        ax.text(1.02, len(keys) - 0.45, "most common wrong\ndestination", fontsize=8,
                transform=ax.get_yaxis_transform(), va="bottom", fontweight="bold")
        for boundary in range(1, len(keys)):
            if keys[boundary][0] != keys[boundary - 1][0]:
                ax.axhline(len(keys) - boundary - 0.5, color=INK_SOFT, lw=0.8)
        ax.axvline(1, color="black", lw=1.2)

    strip_chart("zone-outcomes", StripPanel(rows, names, xlim=(0, 1.015), finish=dividers),
                (11.6, 6.0),
                "share of moved cards whose most probable destination is the right one "
                "(staying put excluded)",
                f"Where does the model send a card the resolution moved? Grey rows: fewer than "
                f"{FEW} cards", legend_anchor=(1.2, 1.0))


def zone_amounts() -> None:
    """Predicted cards at the affected player as the script's NumCards$ is set 1 to 6.

    Seventeen curves per panel tangle, so each checkpoint's curve is drawn faint and each
    stage's median over its checkpoints bold, in the stage's line style.
    """
    a = csv("zone_amounts.csv")
    names = gen2(a.checkpoint)
    amounts = list(range(1, 7))
    columns = [f"amount_{k}" for k in amounts]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), sharey=True)
    for ax, api in zip(axes, ("Draw", "Discard", "Mill")):
        d = by_checkpoint(a[a.api == api])
        for name in names:
            if name in d.index:
                ax.plot(amounts, [d.loc[name, c] for c in columns], **run_line(name),
                        alpha=0.35)
        for kind in ("none", "arm", "A", "B"):
            members = [n for n in names if n in d.index and stage_of(n) == kind]
            if members:
                ax.plot(amounts, d.loc[members, columns].median().values, zorder=4,
                        color=NO_COPIES_GRAY if kind == "none" else INK,
                        ls=STAGE_LINE.get(kind, "-"), lw=2.4)
        ax.plot(amounts, amounts, color="black", lw=1.2)
        ax.text(4.95, 5.85, "the script's\nnumber", fontsize=8, ha="right", va="top")
        if api == "Discard" and "e64 (earlier inputs)" in d.index:
            callout(ax, 6, d.loc["e64 (earlier inputs)", "amount_6"], "e64 (earlier inputs)",
                    dx=-10, dy=22, ha="right")
        if api == "Mill" and "A256 best" in d.index:
            callout(ax, 6, d.loc["A256 best", "amount_6"], "A256 best = last", dx=10, dy=0,
                    ha="left")
        n = int(d.records.max()) if not d.empty else 0
        ax.set_title(f"{api}, {n} records")
        ax.set_xlabel("NumCards$ written into the script")
        ax.set_xticks(amounts)
    axes[0].set_ylabel("predicted cards at the affected player")
    widths = sorted({WIDTH_OF[run_of(n)] for n in names if stage_of(n) != "none"})
    handles = [Line2D([], [], color=WIDTH_COLOUR[w], lw=1.5, alpha=0.5,
                      label=f"{w}-wide e, one checkpoint") for w in widths]
    handles += stage_handles(lambda s: dict(color=INK, ls=STAGE_LINE[s], lw=2.4),
                             label="median, {}")
    handles.append(Line2D([], [], color=NO_COPIES_GRAY, lw=2.4,
                          label="median, arms without copies"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.14),
               fontsize=8.5)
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
    strip_chart("zone-who", StripPanel(rows, names, refs=((0, "the rule"),), xlim=(-0.03, 1.0)),
                (10.2, 3.8),
                "after the target is handed to the other player: share of the predicted cards "
                "still at the originally targeted player",
                "Does the effect follow the player target? Before the flip the targeted player "
                f"holds {min(before_all):.0%} to {max(before_all):.0%} of the predicted cards "
                "(median per effect)", title_style=dict(fontsize=10), legend_anchor=(1.01, 1.05))
