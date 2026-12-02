"""Replacing e and restricting abilities: the ablation, the board-abilities ratios and the
widths at each stage."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from _lib.style import GRAY
from chart_style import WIDTH_COLOUR, save
from lineage import LINES, WIDTHS
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from make_charts_parts.checkpoints import checkpoint_marker, gen2, is_merged, present
from make_charts_parts.data import csv, loss_noise_table, probe_mean
from make_charts_parts.legend import line_handles
from make_charts_parts.strips import StripPanel, StripRow, band, strip_chart, top_down
from make_charts_parts.style import INK, INK_SOFT, PURPLE

#: Each restriction of the board-abilities ablation and the control it is divided by.
BOARD_RATIOS = [("attacker_legal", "legality-static", "attack legality: a static restricts"),
                ("attacker_legal", "legality-keyword",
                 "attack legality: a keyword restricts\n(in the flags: a control)"),
                ("blocker_legal", "legality-static", "block legality: a static restricts"),
                ("blocker_legal", "legality-keyword",
                 "block legality: a keyword restricts\n(in the flags: a control)"),
                ("zone_outcome", "resolution-replacement",
                 "zone outcome: a replacement elsewhere"),
                ("zone_outcome", "resolution-static", "zone outcome: a static elsewhere")]


def board_abilities() -> None:
    """Each checkpoint's loss where a line restricts, over its loss where nothing does."""
    b = csv("board_abilities.csv")
    names = gen2(b.checkpoint)
    rows = []
    for field_name, subset, label in BOARD_RATIOS:
        control = subset.split("-")[0] + "-none"
        d = b[b.field == field_name].drop_duplicates(["checkpoint", "subset"]).pivot(
            index="checkpoint", columns="subset", values="loss")
        ratio = d[subset] / d[control]
        r = ratio[present(names, ratio.index)]

        def range_note(ax, y, r=r):
            ax.text(1.0, y + 0.03, f" ×{r.min():.2g} to ×{r.max():.2g}", fontsize=8,
                    color=INK_SOFT, va="center", transform=ax.get_yaxis_transform(), ha="left")

        # The keyword rows are controls: the keyword flags show those restrictions.
        keyword = subset == "legality-keyword"
        rows.append(StripRow(label, ratio, band_colour="#efe9f7" if keyword else "#f6f6f6",
                             spread=0.28, tick_colour=INK_SOFT if keyword else INK,
                             extra=range_note))

    def log_axis(ax) -> None:
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4], ["×0.1", "×0.25", "×0.5", "×1", "×2", "×4"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    panel = StripPanel(rows, names, refs=((1, "as costly as no restriction"),), setup=log_axis)
    strip_chart("board-abilities", panel, (10.2, 4.6),
                "field loss on the restricted records ÷ field loss on the unrestricted control, "
                "same checkpoint (log scale)",
                "On attack legality a restriction the board snapshot does not list raises every "
                "checkpoint's loss,\nand one the keyword flags show lowers it (shaded purple: "
                "the flag rows, controls)", legend_anchor=(1.12, 1.0))


ABLATION_FIELDS = [("gate", "affected gate"), ("keywords_gained", "keywords gained"),
                   ("power_delta", "power change"), ("damage_taken", "damage taken"),
                   ("life_delta", "life change"), ("counters_delta_p1p1", "+1/+1 counters")]


ABLATION_SCOPES = [("all", "every slot", dict(marker="o", color=GRAY, mec=GRAY)),
                   ("act", "[ACT] slot only", dict(marker="D", color=PURPLE, mec=PURPLE)),
                   ("cards", "card slots only", dict(marker="s", color="white", mec=INK,
                                                     mew=1.1))]


def ablation() -> None:
    """Loss increase per field, scope and replacement, one marker per checkpoint."""
    a = csv("ablation.csv")
    names = gen2(a.checkpoint, copies_only=True)
    a = a[a.checkpoint.isin(names)]
    replacements = [r for r in ("noise", "api-mean", "nearest") if r in set(a.replacement)]
    titles = {"noise": "matched noise", "api-mean": "the mean e of its API type",
              "nearest": "the e of the nearest other text"}
    fig, axes = plt.subplots(1, len(replacements), figsize=(4.1 * len(replacements), 5.0),
                             sharey=True, sharex=True, squeeze=False)
    for ax, rep in zip(axes[0], replacements):
        for i, (y, (field, _)) in enumerate(top_down(ABLATION_FIELDS)):
            band(ax, y, "#f6f6f6" if i % 2 else "white", half=0.45)
            for k, (scope, _, style) in enumerate(ABLATION_SCOPES):
                d = a[(a.replacement == rep) & (a.field == field) & (a.scope == scope)]
                yy = y + (1 - k) * 0.26
                ax.plot(d.loss_increase, np.full(len(d), yy), ls="none", ms=4.5, alpha=0.75,
                        zorder=3, **style)
                med = d.loss_increase.median()
                if abs(med) < 0.1:
                    text = f"{med:+.3f}" if abs(med) >= 0.0005 else "0.000"
                    ax.annotate(text, (d.loss_increase.max(), yy), xytext=(8, 0),
                                textcoords="offset points", fontsize=6.8, va="center",
                                color=INK_SOFT)
        ax.axvline(0, color="black", lw=0.9)
        ax.set_title(f"e replaced with\n{titles[rep]}", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("loss increase")
    axes[0][0].set_yticks(range(len(ABLATION_FIELDS)), [x[1] for x in ABLATION_FIELDS][::-1])
    axes[0][0].set_ylim(-0.5, len(ABLATION_FIELDS) - 0.5)
    axes[0][0].set_xlim(-0.08, 2.05)
    handles = [Line2D([], [], ls="none", ms=6, label=lab, **style)
               for _, lab, style in ABLATION_SCOPES]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12),
               fontsize=8.5, title="where e is replaced (numbers: median, where under 0.1)",
               title_fontsize=8.5)
    fig.suptitle(f"Replacing e: the trunk reads the acting ability's e, not the board's "
                 f"(one marker per checkpoint, the {len(names)} gen-2 checkpoints with copies)",
                 x=0.01, ha="left", y=1.02)
    save(fig, "ablation")


def width_summary() -> None:
    """Slope chart per measure: stage across, one line per width, kept solid, last dashed."""
    ck = csv("checkpoints.csv").set_index("checkpoint")
    g3 = csv("gate3.csv").set_index("checkpoint")
    probe = probe_mean()
    sd = loss_noise_table()
    measures = [(ck.card_disjoint, "card-disjoint loss", "lower is better", "card_disjoint"),
                (ck.game_disjoint, "game-disjoint loss", "lower is better", "game_disjoint"),
                (probe, "probe mean, game-disjoint", "higher is better; no noise estimate,\n"
                 "and the axis spans a few hundredths", None),
                (g3.participation_ratio, "participation ratio of e",
                 "directions e uses; no noise estimate", None)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0))
    for ax, (series, title, sense, noise) in zip(axes, measures):
        tops = []
        for width in WIDTHS:
            arm, a, b = LINES[width]
            colour = WIDTH_COLOUR[width]
            kept = [arm, f"{a} best", f"{b} best"]
            last = [arm, f"{a} last", f"{b} last"]
            if not all(n in series.index for n in kept):
                continue
            ax.plot(range(3), [series[n] for n in kept], color=colour, lw=1.8, zorder=2)
            ax.plot(range(3), [series[n] for n in last], color=colour, lw=1.0, ls="--",
                    zorder=2)
            for x, (k, la) in enumerate(zip(kept, last)):
                ax.plot(x, series[k], zorder=4, **checkpoint_marker(k, 7))
                if la != k and not is_merged(la):
                    ax.plot(x, series[la], zorder=4, **checkpoint_marker(la, 7))
            tops.append(width)
        if noise:
            for x, stage in enumerate(("arm", "A", "B")):
                runs = [LINES[w][x] for w in tops if LINES[w][x] in sd.index]
                values = [series[LINES[w][0] if x == 0 else f"{LINES[w][x]} best"] for w in tops]
                swing = float(np.median([sd.loc[r, noise] for r in runs]))
                leader = min(values)
                ax.add_patch(Rectangle((x - 0.22, leader), 0.44, swing, color="#d9d9d9", lw=0,
                                       zorder=1))
        ax.set_xticks(range(3), ["arm", "A run\nfull rate", "B run\na tenth"])
        ax.set_xlim(-0.35, 2.35)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}\n\n", fontsize=10)
        ax.text(0, 1.02, sense, transform=ax.transAxes, fontsize=8.2, color=INK_SOFT,
                va="bottom")
    handles = line_handles(WIDTHS, stages=(), no_copies=False)
    handles += [Line2D([], [], color=INK_SOFT, lw=1.8, marker="o", label="kept epoch (filled)"),
                Line2D([], [], color=INK_SOFT, lw=1.0, ls="--", marker="o", mfc="white",
                       label="last epoch (hollow)"),
                Patch(color="#d9d9d9", label="one standard deviation of the epoch-to-epoch "
                                             "swing, above the stage's lowest kept loss")]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1),
               fontsize=8.5)
    fig.suptitle("The three widths at each stage of training, every checkpoint trained with "
                 "lethality copies (▲ arm, ■ A run, ● B run; B256's ◐ is its own lowest epoch, "
                 f"{ck.epoch['B256 best']})", x=0.01, ha="left", y=1.13)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "width")
