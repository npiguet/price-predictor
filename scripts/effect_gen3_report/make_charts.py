"""Draw the gen-3 record's run charts from the CSVs beside it.

    python scripts/effect_gen3_report/make_charts.py [CHART_NAME ...]

Reads ``experiments/2026-10-30-effect-model-gen3/data/`` (written by
``build_run_data.py``, ``build_validation_terms.py`` and ``build_deviance_items.py``)
and gen-2's ``embedding_probes.csv``, and writes PNGs into
``experiments/2026-10-30-effect-model-gen3/charts/``. Names on the command line
draw only those charts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from _lib.paths import REPO  # noqa: E402
from _lib.style import BLUE, GRAY, GREEN, INK2, ORANGE, RED, use_probe_style  # noqa: E402

RECORD = REPO / "experiments" / "2026-10-30-effect-model-gen3"
DATA, CHARTS = RECORD / "data", RECORD / "charts"
GEN2_DATA = REPO / "experiments" / "2026-09-18-effect-model-gen2" / "data"
GEN2_PROBES = GEN2_DATA / "embedding_probes.csv"
RUN = "2026-12-09-rule-mask-hard"
#: Gen-2's checkpoint the probes chart compares with: its best 256-wide one.
GEN2_CHECKPOINT = "B256 best"
STRATUM_COLOUR = {"card-disjoint": BLUE, "game-disjoint": ORANGE}


def save(fig, name: str) -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHARTS / f"{name}.png", bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def epochs() -> pd.DataFrame:
    table = pd.read_csv(DATA / "training-epochs.csv")
    return table[table.run == RUN].sort_values("epoch")


def _strata_lines(ax, table: pd.DataFrame, column: str) -> None:
    for stratum, colour in STRATUM_COLOUR.items():
        ax.plot(table.epoch, table[f"{stratum}_{column}"], color=colour, lw=1.6,
                label=f"{stratum} validation games")


def control_components() -> None:
    """The control score's four components per epoch, one panel each."""
    table = epochs()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    titles = {"probes": "probes (rescaled AUC)", "grids": "combat and damage grids",
              "rule_tests": "rule tests", "deviance": "explained deviance"}
    for ax, (column, title) in zip(axes.flat, titles.items()):
        _strata_lines(ax, table, column)
        ax.set_title(title, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Run 1's control-score components per epoch, on each validation stratum's "
                 "selection half", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "control-components")


#: The created-objects head's seven deviance items, grouped as the chart draws them.
CREATED_GROUPS = {
    "yes/no fields: present, token, scripted, creature": (
        "present", "kind_token", "scripted", "type_creature"),
    "count": ("count",),
    "power and toughness": ("power", "toughness"),
}
CREATED_COLOURS = (BLUE, GREEN, ORANGE)


def created_objects() -> None:
    """The created-objects head's explained deviance per kept checkpoint, by
    group of fields, one panel per stratum."""
    items = pd.read_csv(DATA / "deviance-items.csv")
    items = items[(items.run == RUN) & items.item.str.startswith("created_objects.")]
    items = items.assign(field=items.item.str.split(".", n=1).str[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, stratum in zip(axes, STRATUM_COLOUR):
        table = items[items.stratum == stratum]
        ax.axhline(0, color=GRAY, lw=1)
        for (label, fields), colour in zip(CREATED_GROUPS.items(), CREATED_COLOURS):
            mean = (table[table.field.isin(fields)].groupby("epoch").explained.mean())
            ax.plot(mean.index, mean.values, color=colour, lw=1.6, marker="o", ms=2.5,
                    label=label)
        ax.set_title(f"{stratum} validation games", loc="left")
        ax.set_xlabel("epoch (kept checkpoints)")
        ax.text(100, 0.03, "a constant prediction", color=INK2, ha="right", va="bottom",
                fontsize=9)
    axes[0].set_ylabel("explained deviance, mean over\nthe group's fields (clipped at -1)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("Run 1's created-objects head: explained deviance of its fields per kept "
                 "checkpoint, selection halves", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "created-objects-deviance")


#: The heads the card-disjoint loss chart splits the loss into.
LOSS_HEADS = {"per_entity": ("per-entity fields", BLUE),
              "created_objects": ("created objects", ORANGE),
              "verdict": ("verdict", GREEN)}


def card_disjoint_loss() -> None:
    """The card-disjoint validation loss per kept checkpoint by head: as the run
    logs it (each term over its denominator) and in nats per record."""
    terms = pd.read_csv(DATA / "validation-terms.csv")
    terms = terms[(terms.run == RUN) & (terms.stratum == "card-disjoint")
                  & (terms.term != "total")]
    terms = terms.assign(head=terms.term.where(terms.term.str.contains(".", regex=False),
                                               "per_entity.").str.split(".").str[0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, label in ((axes[0], "share", "summed terms, each over its denominator\n"
                                                 "(the logged validation loss)"),
                              (axes[1], "loss", "nats per record")):
        by_head = terms.pivot_table(index="epoch", columns="head", values=column,
                                    aggfunc="sum")
        ax.plot(by_head.index, by_head.sum(axis=1), color=INK2, lw=1.6, label="total")
        for head, (name, colour) in LOSS_HEADS.items():
            ax.plot(by_head.index, by_head[head], color=colour, lw=1.6, label=name)
        ax.set_ylim(0, None)
        ax.set_xlabel("epoch (kept checkpoints)")
        ax.set_ylabel(label)
    axes[0].set_title("as the run logs it", loc="left")
    axes[1].set_title("in nats per record", loc="left")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Run 1's card-disjoint validation loss per kept checkpoint, by head, "
                 "rescored", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "card-disjoint-loss")


#: The relation ablation's components, in the order the chart draws them.
ABLATION_COMPONENTS = {"probes": "probes", "grids": "grids", "rule_tests": "rule tests",
                       "deviance": "explained deviance"}


def relation_ablation() -> None:
    """Each relation variant's change in the reporting half's control score,
    split by component, for the variants that move it by at least 0.002."""
    table = pd.read_csv(DATA / "relation-ablation.csv")
    table = table[(table.run == RUN) & (table.component == "summary")]
    # The run weighs the strata equally, so the control score is their mean.
    mean = table.pivot_table(index="variant", columns="item", values="value", aggfunc="mean")
    change = mean - mean.loc["as trained"]
    change = change[change.score.abs() >= 0.002].sort_values("score")
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.6), sharey=True)
    rows = range(len(change))
    for ax, (column, title) in zip(axes, {"score": "control score",
                                          **ABLATION_COMPONENTS}.items()):
        values = change[column] / (1 if column == "score" else 4)
        ax.barh(rows, values, color=[RED if v < 0 else BLUE for v in values], height=0.6)
        ax.axvline(0, color=GRAY, lw=1)
        ax.set_title(title if column == "score" else f"{title} / 4", loc="left")
        ax.set_xlim(-0.16, 0.02)
    axes[0].set_yticks(rows, ["every relation" if name == "no relations" else name.replace("_", " ")
                             for name in change.index])
    fig.supxlabel("change against the checkpoint as trained (a component's change over 4 "
                  "is its part of the control score's)", fontsize=9)
    fig.suptitle("Run 1, epoch 96: change in the reporting half's control score with a "
                 "relation family removed, by component", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "relation-ablation")


#: The script targets the probes chart shows, in the order drawn, with their labels.
PROBE_TARGETS = {
    "API type": "API type (accuracy)", "line kind": "line kind (accuracy)",
    "mode": "trigger or static mode (accuracy)", "target type": "target type (accuracy)",
    "cost_mana": "mana cost (R²)", "amt_damage": "damage amount (R²)",
    "amt_counters": "counter amount (R²)", "amt_power": "power amount (R²)",
    "amt_toughness": "toughness amount (R²)", "amt_cards": "card amount (R²)",
    "amt_life": "life amount (R²)", "amt_tokens": "token amount (R²)",
}


def linear_probes() -> None:
    """Gen-2's best 256-wide checkpoint against run 1's, per script target."""
    gen3 = pd.read_csv(DATA / "embedding-probes.csv")
    gen3 = gen3[gen3.run == RUN].set_index("target").score
    gen2 = pd.read_csv(GEN2_PROBES)
    gen2 = gen2[gen2.checkpoint == GEN2_CHECKPOINT].set_index("target").score
    targets = list(PROBE_TARGETS)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, (label, scores, colour) in enumerate(
            ((f"gen-2 ({GEN2_CHECKPOINT})", gen2, GRAY),
             ("gen-3 run 1 (epoch 96)", gen3, BLUE))):
        ax.scatter([scores[t] for t in targets], range(len(targets)), s=60, color=colour,
                   label=label, zorder=3, edgecolor="white", linewidth=1.5)
    for row, target in enumerate(targets):
        ax.plot([gen2[target], gen3[target]], [row, row], color=GRAY, lw=1, zorder=2)
    ax.set_yticks(range(len(targets)), [PROBE_TARGETS[t] for t in targets])
    ax.set_xlim(0, 1)
    ax.set_xlabel("out-of-fold score of a linear probe reading e")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Linear probes of each unique ability text's script facts from e, "
                 "gen-2 and gen-3", loc="left")
    fig.tight_layout()
    save(fig, "linear-probes")


#: Every chart, in the order drawn.
CHARTS_DRAWN = (control_components, created_objects, card_disjoint_loss, relation_ablation,
                linear_probes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = [draw.__name__ for draw in CHARTS_DRAWN]
    parser.add_argument("charts", nargs="*", metavar="CHART_NAME",
                        help=f"draw only these charts, of {', '.join(names)} (default: all)")
    only = set(parser.parse_args().charts)
    if unknown := only - set(names):
        parser.error(f"no chart named {', '.join(sorted(unknown))}")
    use_probe_style()
    for draw in CHARTS_DRAWN:
        if not only or draw.__name__ in only:
            draw()


if __name__ == "__main__":
    main()
