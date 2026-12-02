"""The loss field by field: the card-disjoint rise of each continuation, and the first arm
against gen-1."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chart_style import WIDTH_COLOUR, save
from lineage import LINES, WIDTH_OF, WIDTHS
from matplotlib.patches import Patch

from make_charts_parts.data import csv
from make_charts_parts.style import EARLIER_GRAY, GEN1_GRAY, INK, INK_SOFT, NO_COPIES_GRAY, PURPLE

#: (field or group, label, colour)
RISE_GROUPS = [("gate", "affected gate", "#4b2a86"),
               ("poison_delta", "poison", "#b8336a"),
               ("pt", "power & toughness change", "#b9a6d8"),
               ("zone_outcome", "zone outcome", "#8c7a5b"),
               ("other", "the other 42 fields", "#cfcfcf"),
               ("outside", "loss terms outside the 47 fields", "#707070")]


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
    rows = []
    for run in order:
        d = ep[ep.run == run]
        low, last = d.loc[d.card_disjoint.idxmin()], d.loc[d.epoch.idxmax()]
        a = fe[(fe.run == run) & (fe.epoch == low.epoch)].set_index("field").card_disjoint_loss
        b = fe[(fe.run == run) & (fe.epoch == last.epoch)].set_index("field").card_disjoint_loss
        delta = (b - a).fillna(0)
        parts = {"gate": delta.get("gate", 0), "poison_delta": delta.get("poison_delta", 0),
                 "pt": delta.get("power_delta", 0) + delta.get("toughness_delta", 0),
                 "zone_outcome": delta.get("zone_outcome", 0)}
        named = {"gate", "poison_delta", "power_delta", "toughness_delta", "zone_outcome"}
        parts["other"] = delta[[f for f in delta.index if f not in named]].sum()
        total = last.card_disjoint - low.card_disjoint
        parts["outside"] = total - delta.sum()
        rows.append(dict(run=run, low=int(low.epoch), last=int(last.epoch), total=total,
                         **parts))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(df) + 1.9))
    for i, r in df.iterrows():
        y = len(df) - 1 - i
        if r.low == r["last"]:
            ax.text(0.003, y, f"lowest card-disjoint epoch is its last ({r['last']}): no rise",
                    va="center", fontsize=8.2, color=INK_SOFT, style="italic")
        pos, neg = 0.0, 0.0
        for key, label, colour in RISE_GROUPS:
            v = r[key]
            if abs(v) < 1e-9:
                continue
            left = pos if v > 0 else neg + v
            ax.barh(y, abs(v), left=left, height=0.56, color=colour, edgecolor="white", lw=1)
            if abs(v) >= 0.02:
                ax.text(left + abs(v) / 2, y, f"{v:+.3f}", ha="center", va="center",
                        fontsize=7.6, color="white" if key in ("gate", "poison_delta",
                                                              "outside") else INK)
            if v > 0:
                pos += v
            else:
                neg += v
        if r.low != r["last"]:
            ax.plot([r.total, r.total], [y - 0.36, y + 0.36], color=INK, lw=2)
            ax.text(max(pos, r.total) + 0.004, y + 0.1, f"net {r.total:+.3f}", va="center",
                    fontsize=8.4, color=INK, fontweight="bold")
            ax.text(max(pos, r.total) + 0.004, y - 0.2, f"affected gate {r.gate / r.total:.0%} "
                    "of net", va="center", fontsize=7.6, color=RISE_GROUPS[0][2])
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
    ax.legend(handles=[Patch(color=c, label=label) for _, label, c in RISE_GROUPS],
              loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=3, fontsize=8)
    ax.set_title("The affected gate's rise is more than half of every run's net card-disjoint "
                 "rise; poison's comes\nnext, or level with it in run A128, in every run but A64",
                 loc="left",
                 fontsize=10.5, x=-0.2)
    save(fig, "loss-rise-by-field")


def constant_predictor_losses(fe: pd.DataFrame) -> pd.Series:
    """Each field's constant-predictor loss on the card-disjoint sample, ``field``.

    The loss and the explained share satisfy loss = constant × (1 − explained / 100),
    and the constant is the same at every epoch, so each epoch gives one estimate and the
    median over epochs absorbs the rounding of the explained share to whole percent.
    Epochs explaining 97% or more, where that rounding dominates, are left out. A field
    whose loss stays under 0.002 at every epoch, or whose explained share is never
    defined, has no labels in practice: 0.
    """
    d = fe.copy()
    d["constant"] = d.card_disjoint_loss / (1 - d.explained_pct / 100)
    d.loc[(d.explained_pct >= 97) | (d.card_disjoint_loss < 0.002), "constant"] = np.nan
    out = d.groupby("field").constant.median()
    by_field = d.groupby("field")
    empty = (by_field.card_disjoint_loss.max() < 0.002) | by_field.explained_pct.apply(
        lambda x: x.isna().all())
    out[empty & out.isna()] = 0.0
    return out


#: Readable names for the output fields gen1_vs_first_arm names.
FIELD_LABELS = {"gate": "affected gate", "counters_delta_p1p1": "+1/+1 counters",
                "pt_duration": "pt_duration", "zone_outcome": "zone outcome",
                "poison_delta": "poison", "power_delta": "power change",
                "toughness_delta": "toughness change", "life_delta": "life change"}


def gen1_vs_first_arm() -> None:
    """(a) the 47 field terms summed, by epoch; (b) each field's gap at epoch 18.

    Epoch 18 is the epoch of the gen-2 record's table; the gap swings from epoch to epoch
    as much as panel (a) shows, so (b) is one epoch's split, not a mean.
    """
    fe = csv("fields_by_epoch.csv")
    epoch = 18
    first, gen1 = "e64 (earlier inputs)", "gen-1"
    fig = plt.figure(figsize=(13.4, 7.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.3], wspace=0.62)
    ax, bax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    styles = {gen1: dict(color=GEN1_GRAY, lw=1.8, ls="-", marker="X", ms=4),
              first: dict(color=EARLIER_GRAY, lw=1.8, ls=(0, (4, 2)), marker="^", ms=4,
                          mec="#666666"),
              "e64": dict(color=NO_COPIES_GRAY, lw=1.8, ls="-", marker="^", ms=4,
                          mec="#666666")}
    labels = {gen1: "gen-1", first: "arm e64 (earlier inputs)", "e64": "arm e64"}
    for run, style in styles.items():
        d = fe[fe.run == run].groupby("epoch").card_disjoint_loss.sum()
        ax.plot(d.index, d.values, label=labels[run], **style)
    ax.axvline(epoch, color=INK_SOFT, lw=0.8, ls=":")
    ax.text(epoch + 0.5, 4.68, f"epoch {epoch}: panel (b)", fontsize=7.8, color=INK_SOFT,
            va="top")
    ax.set_xlim(0, fe[fe.run == gen1].epoch.max() + 1)
    ax.set_ylim(2.8, 4.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel("card-disjoint loss, the 47 output-field terms summed")
    ax.legend(fontsize=8.3, loc="lower left")
    ax.set_title("(a) The shared part of the loss, by epoch", pad=10)

    at = fe[fe.epoch == epoch].pivot(index="field", columns="run", values="card_disjoint_loss")
    gap = (at[first] - at[gen1]).fillna(0)
    const = {run: constant_predictor_losses(fe[fe.run == run]) for run in (gen1, first)}
    mana = [f for f in gap.index if f.startswith("mana_delta_")]
    # The affected gate is drawn whatever its gap: its constant-predictor loss fell.
    rows = [(f, [f], gap[f]) for f in gap.index
            if f not in mana and (abs(gap[f]) >= 0.01 or f == "gate")]
    rows.append(("mana deltas, six fields", mana, gap[mana].sum()))
    shown = {f for _, fs, _ in rows for f in fs}
    rest = [f for f in gap.index if f not in shown]
    rows.sort(key=lambda r: -r[2])
    rows.append((f"the other {len(rest)} fields", rest, gap[rest].sum()))
    larger, similar, smaller = PURPLE, "#bdbdbd", "#e3a39b"
    added = {"larger": 0.0, "other": 0.0}  # the trailing fields' loss, by colour
    for i, (label, fields, value) in enumerate(rows):
        y = len(rows) - 1 - i
        c1 = const[gen1].reindex(fields).sum(min_count=1)
        c2 = const[first].reindex(fields).sum(min_count=1)
        if label.startswith("the other"):
            colour, note = "#e8e8e8", ""
        else:
            ratio = np.inf if c1 == 0 and c2 > 0 else c2 / c1 if c1 else 1.0
            colour = larger if ratio >= 1.25 else smaller if ratio <= 0.8 else similar
            note = f"{c1:.2f} → {c2:.2f}"
        if value > 0:
            added["larger" if colour == larger else "other"] += value
        bax.barh(y, value, height=0.66, color=colour, edgecolor="white", lw=0.8)
        name = FIELD_LABELS.get(label, label.replace("counters_delta_", "counters: ")
                                .replace("_", " "))
        bax.text(-0.103, y, name, ha="right", va="center", fontsize=8.2)
        bax.text(1.03, y, note, ha="left", va="center", fontsize=7.6, color=INK_SOFT,
                 transform=bax.get_yaxis_transform())
        bax.text(value + (0.003 if value >= 0 else -0.003), y, f"{value:+.3f}",
                 ha="left" if value >= 0 else "right", va="center", fontsize=7.2, color=INK)
    total = gap.sum()
    share = added["larger"] / (added["larger"] + added["other"])
    bax.axvline(0, color=INK, lw=0.9)
    bax.set_yticks([])
    bax.set_ylim(-0.6, len(rows) - 0.4)
    bax.set_xlim(-0.1, 0.125)
    bax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
    bax.grid(axis="y", visible=False)
    bax.text(1.03, len(rows) - 0.4, "constant-predictor\nloss, gen-1 → gen-2", fontsize=7.6,
             color=INK_SOFT, va="bottom", transform=bax.get_yaxis_transform())
    bax.set_xlabel(f"arm e64 (earlier inputs) minus gen-1, card-disjoint loss at epoch {epoch}"
                   "\n(right: gen-2 trails; left: gen-2 leads)")
    bax.set_title(f"(b) The gap of {total:+.2f} at epoch {epoch}, field by field", pad=10,
                  x=-0.3)
    bax.legend(handles=[Patch(color=larger, label="gen-2's constant-predictor loss is a "
                              "quarter or more higher, or new"),
                        Patch(color=similar, label="within a fifth either way"),
                        Patch(color=smaller, label="a fifth or more lower, or gone"),
                        Patch(color="#e8e8e8", label="fields under 0.01 either way, summed")],
               loc="upper center", fontsize=7.8, bbox_to_anchor=(0.3, -0.13), ncol=2)
    fig.suptitle("Arms e64 (earlier inputs) and e64 sat above gen-1 on the 47 output-field "
                 "terms at every epoch from 4 on but one. At epoch 18,\nfields whose "
                 "constant-predictor loss "
                 f"gen-2's corpus made larger or new carry {share:.0%} of the loss the "
                 "trailing fields add", x=0.01, ha="left", y=1.01)
    save(fig, "gen1-vs-first-arm")
