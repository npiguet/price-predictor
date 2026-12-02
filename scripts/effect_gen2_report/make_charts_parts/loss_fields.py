"""Where each continuation run's card-disjoint rise comes from, field by field.

Its figures are drawn for the gen-2 record; their titles state that record's findings.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from chart_style import WIDTH_COLOUR, save
from lineage import LINES, WIDTH_OF, WIDTHS
from matplotlib.patches import Patch

from make_charts_parts.data import csv
from make_charts_parts.style import INK, INK_SOFT

#: (field or group, label, colour)
RISE_GROUPS = [("gate", "affected gate", "#4b2a86"),
               ("poison_delta", "poison", "#b8336a"),
               ("pt", "power & toughness change", "#b9a6d8"),
               ("zone_outcome", "zone outcome", "#8c7a5b"),
               ("other", "the other 42 fields", "#cfcfcf"),
               ("outside", "loss terms outside the 47 fields", "#707070")]
#: The fields RISE_GROUPS names; every other field's change goes into "other".
NAMED_FIELDS = {"gate", "poison_delta", "power_delta", "toughness_delta", "zone_outcome"}
#: The groups whose segment is dark enough for white text.
WHITE_TEXT = ("gate", "poison_delta", "outside")


def rise_row(ep: pd.DataFrame, fe: pd.DataFrame, run: str) -> dict:
    """One run's change in card-disjoint loss from its lowest epoch to its last, per group
    of ``RISE_GROUPS``, with the epochs and the net change."""
    d = ep[ep.run == run]
    low, last = d.loc[d.card_disjoint.idxmin()], d.loc[d.epoch.idxmax()]
    a = fe[(fe.run == run) & (fe.epoch == low.epoch)].set_index("field").card_disjoint_loss
    b = fe[(fe.run == run) & (fe.epoch == last.epoch)].set_index("field").card_disjoint_loss
    delta = (b - a).fillna(0)
    parts = {"gate": delta.get("gate", 0), "poison_delta": delta.get("poison_delta", 0),
             "pt": delta.get("power_delta", 0) + delta.get("toughness_delta", 0),
             "zone_outcome": delta.get("zone_outcome", 0)}
    parts["other"] = delta[[f for f in delta.index if f not in NAMED_FIELDS]].sum()
    total = last.card_disjoint - low.card_disjoint
    parts["outside"] = total - delta.sum()
    return dict(run=run, low=int(low.epoch), last=int(last.epoch), total=total, **parts)


def stack_rise(ax, y: float, r: pd.Series) -> float:
    """The groups' segments, rises stacked right of 0 and falls left; returns the rises'
    end."""
    pos, neg = 0.0, 0.0
    for key, _, colour in RISE_GROUPS:
        v = r[key]
        if abs(v) < 1e-9:
            continue
        left = pos if v > 0 else neg + v
        ax.barh(y, abs(v), left=left, height=0.56, color=colour, edgecolor="white", lw=1)
        if abs(v) >= 0.02:
            ax.text(left + abs(v) / 2, y, f"{v:+.3f}", ha="center", va="center",
                    fontsize=7.6, color="white" if key in WHITE_TEXT else INK)
        pos, neg = (pos + v, neg) if v > 0 else (pos, neg + v)
    return pos


def draw_net(ax, y: float, r: pd.Series, pos: float) -> None:
    """The net change as a black tick, written with the affected gate's share of it."""
    ax.plot([r.total, r.total], [y - 0.36, y + 0.36], color=INK, lw=2)
    ax.text(max(pos, r.total) + 0.004, y + 0.1, f"net {r.total:+.3f}", va="center",
            fontsize=8.4, color=INK, fontweight="bold")
    ax.text(max(pos, r.total) + 0.004, y - 0.2, f"affected gate {r.gate / r.total:.0%} "
            "of net", va="center", fontsize=7.6, color=RISE_GROUPS[0][2])


def draw_rise_row(ax, y: float, r: pd.Series) -> None:
    """One run's bar; a run whose lowest epoch is its last says it has no rise."""
    if r.low == r["last"]:
        ax.text(0.003, y, f"lowest card-disjoint epoch is its last ({r['last']}): no rise",
                va="center", fontsize=8.2, color=INK_SOFT, style="italic")
    pos = stack_rise(ax, y, r)
    if r.low != r["last"]:
        draw_net(ax, y, r, pos)


def frame_rise_axes(ax, df: pd.DataFrame) -> None:
    """Each run named in its width's colour with its epochs, the zero line and the limits."""
    ax.set_yticks(range(len(df)),
                  [f"{r.run}   epoch {r.low} → {r['last']}" for _, r in df.iterrows()][::-1])
    for label in ax.get_yticklabels():
        run = label.get_text().split()[0]
        label.set_color(WIDTH_COLOUR[WIDTH_OF[run]])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(min(-0.06, df[[k for k, _, _ in RISE_GROUPS]].clip(upper=0).sum(axis=1).min()
                    - 0.01), df.total.max() + 0.07)
    ax.set_xlabel("change in card-disjoint loss from the run's lowest card-disjoint epoch to its "
                  "last; rises right, falls left, black tick = net change")
    ax.grid(axis="y", visible=False)


def loss_rise_by_field() -> None:
    """Each continuation run's change in card-disjoint loss, lowest epoch to last, by field.

    The 47 per-field terms of ``fields_by_epoch.csv`` do not sum to gen-2's total
    card-disjoint loss: about 0.4 to 0.6 of it lies in terms outside them, and the change
    in that remainder is drawn as its own segment. The bars stack rises and falls apart,
    so the affected gate's share is printed against the net change, the black tick.
    """
    ep = csv("epochs.csv")
    fe = csv("fields_by_epoch.csv")
    order = [r for w in WIDTHS for r in LINES[w][1:] if r in set(ep.run)]
    df = pd.DataFrame([rise_row(ep, fe, run) for run in order])
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(df) + 1.9))
    for i, r in df.iterrows():
        draw_rise_row(ax, len(df) - 1 - i, r)
    frame_rise_axes(ax, df)
    ax.legend(handles=[Patch(color=c, label=label) for _, label, c in RISE_GROUPS],
              loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=3, fontsize=8)
    ax.set_title("The affected gate's rise is more than half of every run's net card-disjoint "
                 "rise; poison's comes\nnext, or level with it in run A128, in every run but A64",
                 loc="left",
                 fontsize=10.5, x=-0.2)
    save(fig, "loss-rise-by-field")
