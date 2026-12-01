"""Render the figures embedded in experiments/2026-08-27-scorer-preferences.md.

Reads the probe outputs in ``--probes-dir`` (the run directory the t*-scripts
wrote) and writes ``2026-08-27-scorer-*.png`` / ``.svg`` into ``--images-dir``
(``experiments/images/`` for the record). Requires matplotlib.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.jsonio import read_json
from _lib.style import BLUE, GRAY, GREEN, ORANGE, RED, figure_saver, plt, use_probe_style

PREFIX = "2026-08-27-scorer"


@dataclass(frozen=True)
class Inputs:
    """The probe run directory the figures read, and the converted cards."""

    probes: Path
    cards_path: Path


def fig_calibration(inputs: Inputs, save: Callable) -> None:
    c = read_json(inputs.probes / "t7_results.json")["C_per_set_calibration"]
    cal, platt = c["calibration"], c["platt"]
    d = np.array([r["mean_delta"] for r in cal])
    emp = np.array([r["emp_p"] for r in cal])
    xs = np.linspace(-6, 6, 200)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(xs, 1 / (1 + np.exp(-(platt["intercept"] + platt["slope"] * xs))),
            color=BLUE, label=f"fit: sigmoid({platt['intercept']:+.2f} + {platt['slope']:.2f}·Δ)")
    ax.plot(xs, 1 / (1 + np.exp(-xs)), color=GRAY, ls="--",
            label="training objective: sigmoid(Δ)")
    ax.plot(d, emp, "o", color=ORANGE, ms=6, label="held-out matches (deciles)")
    ax.axhline(0.5, color=GRAY, lw=0.6)
    ax.set_xlabel("score difference  s(A) − s(B)")
    ax.set_ylabel("P(A wins the Bo7 match)")
    ax.set_title("One score unit ≈ +18 winrate points; the raw sigmoid overshoots")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "calibration")


def fig_ablation(inputs: Inputs, save: Callable) -> None:
    cond = read_json(inputs.probes / "t5_ablation.json")["conditions"]
    rows = [("full model", cond["full"]["acc"], BLUE),
            ("text shuffled within deck", cond["text_shuffle"]["acc"], BLUE),
            ("det features → corpus mean", cond["det_mean"]["acc"], ORANGE),
            ("text block → corpus mean", cond["text_mean"]["acc"], ORANGE),
            ("both → corpus mean", cond["both_mean"]["acc"], GRAY)]
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [r[2] for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.barh(labels, vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(0.5, color=RED, lw=1, ls=":")
    ax.text(0.501, -0.45, "coin flip", color=RED, fontsize=8)
    ax.set_xlim(0.45, 0.76)
    ax.set_xlabel("held-out accuracy (4,708 Bo7 matches)")
    ax.set_title("Erasing card text costs 9 points; erasing the 32 hand features costs 2")
    save(fig, "ablation")


def fig_pc_truncation(inputs: Inputs, save: Callable) -> None:
    rows = read_json(inputs.probes / "t6_results.json")["p1_pc_truncation"]["rows"]
    ks = [r["k"] for r in rows]
    x = np.arange(len(ks))
    acc = [r["match_acc"] for r in rows]
    rho = [r["spearman_vs_full"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(x, rho, "o-", color=ORANGE, label="ranking agreement with full model (ρ)")
    ax.plot(x, acc, "s-", color=BLUE, label="held-out accuracy")
    ax.axhline(acc[-1], color=BLUE, lw=0.6, ls="--")
    ax.text(0.1, acc[-1] + 0.012, f"full model {acc[-1]:.3f}", color=BLUE, fontsize=8)
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("top-k principal components of the text block kept")
    ax.set_ylabel("")
    ax.set_ylim(0.2, 1.05)
    ax.set_title("Two text directions reproduce held-out accuracy; four saturate it")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "pc-truncation")


def fig_builder_scores(inputs: Inputs, save: Callable) -> None:
    df = pd.read_csv(inputs.probes / "t0_decks.csv")
    order = ["random", "forge-8sub", "forge-3sub", "forge-best", "gen1", "gen2a",
             "gen2b1", "gen2ba", "gen3-128", "gen3-256", "gen4-256", "gen4-512", "gen5"]
    m = df.groupby("method")["score"].mean().reindex(order)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    cols = [GRAY if x.startswith(("random", "forge")) else BLUE for x in order]
    cols[3] = ORANGE
    ax.barh(order, m.values, color=cols, height=0.62)
    for i, v in enumerate(m.values):
        ax.text(v + (0.06 if v >= 0 else -0.06), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    fb, g5, rd = m["forge-best"], m["gen5"], m["random"]
    ax.set_ylim(-1.9, 13.9)
    ax.annotate("", xy=(fb, -1.1), xytext=(rd, -1.1),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1))
    ax.text((rd + fb) / 2, -1.75, f"coherence: {fb - rd:.1f} units", color=RED,
            ha="center", fontsize=8)
    ax.annotate("", xy=(g5, 13.1), xytext=(fb, 13.1),
                arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1))
    ax.text((fb + g5) / 2, 13.45, f"quality: {g5 - fb:.1f}", color=GREEN,
            ha="center", fontsize=8)
    ax.set_xlabel("mean score of the builder's decks (42,525 decks)")
    ax.set_title("Three quarters of the score range separates incoherent decks from coherent ones")
    save(fig, "builder-scores")


def fig_shape_ladders(inputs: Inputs, save: Callable) -> None:
    lad = pd.read_csv(inputs.probes / "t3_ladders.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))

    ax = axes[0]
    b = lad[lad.ladder == "B_creature"].copy()
    b["cc"] = b.realized_x.round().astype(int)
    g = b.groupby("cc")["delta"].agg(["mean", "sem", "count"])
    g = g[g["count"] >= 30]
    ax.errorbar(g.index, g["mean"], yerr=g["sem"], fmt="o-", color=BLUE, capsize=2)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xlabel("creatures among 23 spells")
    ax.set_ylabel("Δscore vs as-built deck")
    ax.set_title("Creature optimum: 19–20;\ntoo few punished harder")

    ax = axes[1]
    c = lad[lad.ladder == "C_curve"].copy()
    c["mv"] = (c.realized_x * 4).round() / 4
    g = c.groupby("mv")["delta"].agg(["mean", "sem", "count"])
    g = g[g["count"] >= 20]
    ax.errorbar(g.index, g["mean"], yerr=g["sem"], fmt="o-", color=BLUE, capsize=2)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xlabel("mean spell mana value")
    ax.set_title("Curve optimum: MV 3.2–3.3;\ncheap punished harder than expensive")

    ax = axes[2]
    width = 0.38
    for off, name, colr, lbl in ((-width / 2, "A_color", BLUE, "any card of a new color"),
                                 (width / 2, "E_splash", ORANGE, "single-pip splash card")):
        sub = lad[lad.ladder == name]
        rungs = sorted(r for r in sub.rung.unique() if r > 0)
        means = [sub[sub.rung == r]["delta"].mean() for r in rungs]
        marg = np.diff([0.0] + means)
        ax.bar(np.array(rungs[:3]) + off, marg[:3], width, color=colr, label=lbl)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks([1, 2, 3], ["1st", "2nd", "3rd"])
    ax.set_xlabel("k-th card of the new color")
    ax.set_title("Color penalty is a threshold:\nthe first off-color card pays it")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("")
    fig.tight_layout()
    save(fig, "shape-ladders")


def fig_card_values(inputs: Inputs, save: Callable) -> None:
    from _domain.card import Card
    from _domain.card_features import card_classes
    from scorer_probes import probe_lib as pl

    df = pd.read_csv(inputs.probes / "t2_card_values.csv")
    df = df[df.v_swap.notna() & (df.det_is_land == 0)].copy()

    loc = pl.ConvertedCardLocator(inputs.cards_path)
    classes = pd.DataFrame([card_classes(Card(t) if (t := loc.load_text(name)) else Card.of(""))
                            for name in df.name], index=df.index)
    df = pd.concat([df, classes], axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))

    ax = axes[0]
    buckets = [(0, 1.5, "0–1"), (1.5, 2.5, "2"), (2.5, 3.5, "3"),
               (3.5, 4.5, "4"), (4.5, 5.5, "5"), (5.5, 99, "6+")]
    cre = df[df.is_creature == True]  # noqa: E712
    xs = np.arange(len(buckets))
    for off, mask, colr, lbl in ((-0.19, cre.has_flying == False, GRAY, "ground creature"),  # noqa: E712
                                 (0.19, cre.has_flying == True, BLUE, "flying creature")):  # noqa: E712
        vals = [cre[mask & (cre.mv >= lo) & (cre.mv < hi)].v_swap.mean()
                for lo, hi, _ in buckets]
        ax.bar(xs + off, vals, 0.38, color=colr, label=lbl)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks(xs, [b[2] for b in buckets])
    ax.set_xlabel("mana value")
    ax.set_ylabel("mean swap-in value (0 = median deck card)")
    ax.set_title("Expensive preferred at the margin;\nthe flying premium grows with size")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[1]
    ncre = df[df.is_creature == False]  # noqa: E712
    classes = [
        ("creature", cre.v_swap),
        ("planeswalker", df[df.is_pw].v_swap),
        ("removal (instant or sorcery)",
         ncre[(ncre.is_removal == True)].v_swap),  # noqa: E712
        ("counterspell", df[df.is_counter].v_swap),
        ("vehicle", df[df.is_vehicle].v_swap),
        ("X-cost spell", df[df.x_cost].v_swap),
        ("card draw", ncre[ncre.draws_cards == True].v_swap),  # noqa: E712
        ("combat trick", df[df.is_trick].v_swap),
        ("other noncreature", ncre[(ncre.is_removal == False)  # noqa: E712
                                   & (ncre.draws_cards == False)].v_swap),  # noqa: E712
    ]
    classes.sort(key=lambda t: t[1].mean())
    names = [f"{n}  (n={len(v)})" for n, v in classes]
    vals = [v.mean() for _, v in classes]
    cols = [BLUE if v > -0.05 else (ORANGE if v > -0.2 else RED) for v in vals]
    ax.barh(names, vals, color=cols, height=0.62)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("mean swap-in value")
    ax.set_title("Creatures and planeswalkers on top;\ntricks and durdle at the bottom")

    fig.tight_layout()
    save(fig, "card-values")


def fig_pc_labels(inputs: Inputs, save: Callable) -> None:
    data = read_json(inputs.probes / "text_pc_labels.json")
    ks = data["ks"]
    x = np.arange(len(ks))
    series = [("played_rate", data["r2"]["shrunk_played_rate"], BLUE, "o", "-"),
              ("cast_lift", data["r2"]["shrunk_cast_lift"], GREEN, "^", "-"),
              ("score_play", data["r2"]["shrunk_score_play"], ORANGE, "s", "-"),
              ("score_draw", data["r2"]["shrunk_score_draw"], ORANGE, "v", "--"),
              ("color_lift (avg of 5)", data["r2"]["color_lift_avg"], RED, "d", "-")]

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for name, ys, colr, marker, ls in series:
        ax.plot(x, ys, marker=marker, ls=ls, color=colr, label=name,
                fillstyle="none" if ls == "--" else "full")
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("top-k principal components of the text block")
    ax.set_ylabel(f"R² of the label on the top-k PCs ({data['n_cards']:,} cards)")
    ax.set_ylim(0, 0.9)
    ax.set_title("PC1 is the played-rate axis, PC2 adds winnability;\ncolor affinity never arrives")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    save(fig, "pc-labels")


def fig_label_weights(inputs: Inputs, save: Callable) -> None:
    data = read_json(inputs.probes / "t5c_results.json")
    axes_order = [("winnability", ORANGE), ("played_rate", BLUE), ("cast_lift", GREEN)]
    key = {"winnability": "winnability", "played_rate": "shrunk_played_rate",
           "cast_lift": "shrunk_cast_lift"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    betas = [data["assoc"]["beta"][key[n]] for n, _ in axes_order]
    ax1.bar([n for n, _ in axes_order], betas, color=[c for _, c in axes_order],
            width=0.55)
    for i, v in enumerate(betas):
        ax1.text(i, v + 0.015, f"{v:+.2f}", ha="center", fontsize=9)
    ax1.set_ylabel("standardized β on card values")
    ax1.set_ylim(0, 0.8)
    ax1.set_title(f"association\n(joint regression, "
                  f"{data['assoc']['n_cards']:,} cards)")

    names2 = [n for n, _ in axes_order] + ["PC1", "PC2"]
    cols2 = [c for _, c in axes_order] + [GRAY, GRAY]
    caus = [data["causal"][n] for n in names2]
    vals = [c["mean_dscore_per_sd"] for c in caus]
    errs = [2 * c["se"] for c in caus]
    ax2.bar(names2, vals, yerr=errs, color=cols2, width=0.55,
            error_kw=dict(lw=1, capsize=3, ecolor="#333333"))
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax2.text(i, v + e + 0.002, f"{v:+.3f}", ha="center", fontsize=8)
    ax2.set_ylabel("Δscore per +1 sd on one card")
    ax2.set_title(f"causal\n(text-direction perturbation, "
                  f"{caus[0]['n_decks']} decks)")

    fig.suptitle("The scorer pulls hardest on the winnability axis", y=1.04)
    fig.tight_layout()
    save(fig, "label-weights")


def fig_det_groups(inputs: Inputs, save: Callable) -> None:
    data = read_json(inputs.probes / "t5_groups.json")
    n_features = data["meta"]["group_features"]
    rows = [{"group": g, **m} for g, m in data["conditions"].items() if g in n_features]
    subset_of_cost = {"color pips only", "mana value only"}
    rows = sorted(rows, key=lambda r: r["d_acc"])

    labels, vals, errs, cols = [], [], [], []
    for r in rows:
        name = r["group"]
        label = f"{name}  [{n_features[name]}]"
        if name in subset_of_cost:
            label = "   └ " + label
        labels.append(label)
        vals.append(100 * r["d_acc"])
        errs.append(200 * r["paired_se"])
        if name == "all 32":
            cols.append(ORANGE)
        elif abs(r["z"]) >= 2:
            cols.append(BLUE)
        else:
            cols.append(GRAY)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(labels, vals, xerr=errs, color=cols, height=0.62,
            error_kw=dict(lw=1, capsize=2.5, ecolor="#333333"))
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(min(v - e, 0) - 0.06, i, f"{v:+.2f}", va="center", ha="right", fontsize=8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("change in held-out accuracy when the group is erased (pp; bars ±2 paired SE)")
    ax.set_title("Color pips carry most of the deterministic features' contribution")
    ax.margins(x=0.12)
    save(fig, "det-groups")


def fig_color_economics(inputs: Inputs, save: Callable) -> None:
    data = read_json(inputs.probes / "post_hoc_colors.json")["by_colors"]
    tiers = ["2", "3", "4+"]
    x = np.arange(len(tiers))
    main = [data[t]["main_q"] for t in tiers]
    splash = [data[t]["splash_q"] for t in tiers]

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(x - 0.19, main, 0.38, color=BLUE, label="main-color cards")
    ax.bar([xi + 0.19 for xi, s in zip(x, splash) if s is not None],
           [s for s in splash if s is not None], 0.38, color=ORANGE,
           label="off-color cards")
    for xi, (m, s, t) in enumerate(zip(main, splash, tiers)):
        ax.text(xi - 0.19, m + 0.001, f"{m:.3f}", ha="center", fontsize=8)
        if s is not None:
            ax.text(xi + 0.19, s + 0.001, f"{s:.3f}", ha="center", fontsize=8)
        ax.text(xi, -0.008, f"n={data[t]['decks']:,}", ha="center", fontsize=8,
                color=GRAY)
    ax.set_xticks(x, [t + " colors" for t in tiers])
    ax.set_ylabel("mean win-rate label (shrunk_score_play)")
    ax.set_ylim(-0.012, 0.085)
    ax.set_title("A color is added only for better-than-average cards")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "color-economics")



def fig_land_adds(inputs: Inputs, save: Callable) -> None:
    df = pd.read_csv(inputs.probes / "t1_add_deltas.csv")
    sp = df[df.is_land == False]  # noqa: E712
    groups = [
        ("land producing the deck's colors", df[df.land_class == "on_color_land"]),
        ("off-color land", df[df.land_class == "off_color_land"]),
        ("colorless-producing land", df[df.land_class == "colorless_land"]),
        ("on-color spell", sp[sp.on_color == True]),  # noqa: E712
        ("off-color spell", sp[sp.on_color == False]),  # noqa: E712
    ]
    labels = [g[0] for g in groups][::-1]
    vals = [g[1].delta_add.mean() for g in groups][::-1]
    shares = [(g[1].delta_add > 0).mean() for g in groups][::-1]
    cols = [BLUE if "land" in ln else ORANGE for ln in labels]

    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.barh(labels, vals, color=cols, height=0.6)
    for i, (v, s) in enumerate(zip(vals, shares)):
        ax.text(v - 0.012, i, f"{v:+.2f}  ({100 * s:.0f}% positive)",
                va="center", ha="right", fontsize=8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlim(-0.75, 0.1)
    ax.set_xlabel("mean Δscore from adding the card to a built deck (400 contexts)")
    ax.set_title("Lands are the least-refused addition, and land classes are\n"
                 "priced correctly inside the size prior")
    save(fig, "land-adds")


def fig_synergy_dose(inputs: Inputs, save: Callable) -> None:
    a = read_json(inputs.probes / "t4_results.json")["A_dose_response"]["dose_curve"]
    ks = sorted(int(k) for k in a)
    pay = [a[str(k)]["m_pay"]["mean"] for k in ks]
    pay_se = [a[str(k)]["m_pay"]["se"] for k in ks]
    ctl = [a[str(k)]["m_ctl"]["mean"] for k in ks]
    ctl_se = [a[str(k)]["m_ctl"]["se"] for k in ks]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.errorbar(ks, pay, yerr=pay_se, fmt="o-", color=BLUE, capsize=3,
                label="synergy payoff card")
    ax.errorbar(ks, ctl, yerr=ctl_se, fmt="s-", color=GRAY, capsize=3,
                label="matched control card")
    ax.set_xticks(ks)
    ax.set_xlabel("on-mechanism enablers swapped into the deck")
    ax.set_ylabel("swap-in marginal of the card")
    ax.set_ylim(0, 0.16)
    ax.set_title("Enabler density does not separate a payoff from its control")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "synergy-dose")


def _t8(probes: Path):
    df = pd.read_csv(probes / "t8_noncreature_mix.csv")
    return df.assign(family=df.family.replace({"utility removal": "artifact/ench/land removal",
                                               "buff": "aura / equipment"}))


def fig_noncreature_mix(inputs: Inputs, save: Callable) -> None:
    df = _t8(inputs.probes)
    g = df.groupby("family").agg(avail=("avail", "sum"), taken=("taken", "sum"),
                                 exp=("expected", "sum"))
    g["lift"] = g.taken / g.exp
    g["share"] = 100 * g.taken / g.taken.sum()
    g = g[g.avail >= 800].sort_values("lift")
    g.index = [f"{k}  (n={v:,})" for k, v in zip(g.index, g.avail)]
    # three bands, so the colors say what the prose says: preferred, at par, refused
    cols = [BLUE if v > 1.05 else GRAY if v >= 0.95 else ORANGE for v in g.lift]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), sharey=True,
                             gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    ax.barh(g.index, g.lift, color=cols, height=0.66)
    for i, v in enumerate(g.lift):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8)
    ax.axvline(1.0, color=GRAY, lw=1, ls="--")
    ax.set_xlim(0, 1.85)
    ax.set_xlabel("take rate ÷ expectation from label, cost and color count\n"
                  "(dashed line: taken as often as any card of the same quality)")
    ax.set_title("Removal, bounce, token makers and auras clear par;\n"
                 "combat tricks and fogs are refused")

    ax = axes[1]
    ax.barh(g.index, g.share, color=cols, height=0.66)   # same coding as the left panel
    for i, v in enumerate(g.share):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 62)
    ax.set_xlabel("share of the deck's noncreature slots")
    ax.set_title("Half of every noncreature slot\ngoes to removal")
    fig.subplots_adjust(wspace=0.05)
    save(fig, "noncreature-mix")


def fig_noncreature_colors(inputs: Inputs, save: Callable) -> None:
    df = _t8(inputs.probes)
    df = df[df.colors.str.len() <= 1]
    piv = df.pivot_table(index="colors", columns="family", values="taken",
                         aggfunc="sum").fillna(0)
    piv = 100 * piv.div(piv.sum(axis=1), axis=0)
    order = ["removal", "aura / equipment", "token maker", "card draw", "bounce",
             "counterspell", "combat trick", "ramp / fixing"]
    rest = piv.drop(columns=order).sum(axis=1)
    piv = piv[order]
    piv["everything else"] = rest
    names = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green",
             "C": "Colorless"}
    rows = ["W", "U", "B", "R", "G", "C"][::-1]
    palette = [RED, GREEN, "#c9a227", BLUE, "#6fa8d6", "#8e7cc3", ORANGE,
               "#a0714f", GRAY]

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    left = np.zeros(len(rows))
    for col, color in zip(piv.columns, palette):
        vals = piv.loc[rows, col].values
        ax.barh(range(len(rows)), vals, left=left, color=color, height=0.68,
                label=col, edgecolor="white", lw=0.6)
        for i, (v, l0) in enumerate(zip(vals, left)):
            if v >= 6.5:
                ax.text(l0 + v / 2, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, color="white")
        left += vals
    ax.set_yticks(range(len(rows)), [names[r] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of that color's noncreature deck slots (%)")
    ax.set_title("Removal takes the plurality in every color but blue and green:\n"
                 "red spends 82% of its noncreature slots there, blue 12%")
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="y", visible=False)
    save(fig, "noncreature-colors")


FIGURES = [
    fig_calibration, fig_ablation, fig_pc_truncation, fig_pc_labels, fig_label_weights,
    fig_det_groups, fig_builder_scores, fig_shape_ladders, fig_color_economics,
    fig_land_adds, fig_card_values, fig_synergy_dose, fig_noncreature_mix,
    fig_noncreature_colors,
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes-dir", type=Path, required=True,
                    help="The run directory the scorer probes wrote their outputs to.")
    ap.add_argument("--cards-path", type=Path, required=True,
                    help="Converted cards, for the card-values figure's card classes.")
    ap.add_argument("--images-dir", type=Path, required=True,
                    help="Where the figures go (experiments/images/ for the record).")
    args = ap.parse_args()
    use_probe_style()
    save = figure_saver(PREFIX, args.images_dir)
    inputs = Inputs(args.probes_dir, args.cards_path)
    for draw in FIGURES:
        draw(inputs, save)
    print("done ->", args.images_dir)


if __name__ == "__main__":
    main()
