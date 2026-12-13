"""Draw the gen-3 record's run charts from the CSVs beside it.

    python scripts/effect_gen3_report/make_charts.py [CHART_NAME ...]

Reads ``experiments/2026-10-30-effect-model-gen3/data/`` (written by
``build_run_data.py``) and gen-2's ``embedding_probes.csv``, and writes PNGs into
``experiments/2026-10-30-effect-model-gen3/charts/``. Names on the command line
draw only those charts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from _lib.paths import REPO  # noqa: E402
from _lib.style import BLUE, GRAY, INK2, ORANGE, use_probe_style  # noqa: E402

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


def created_objects() -> None:
    """The created-objects head's mean explained deviance per epoch."""
    table = epochs()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axhline(0, color=GRAY, lw=1)
    _strata_lines(ax, table, "deviance_created_objects")
    ax.text(table.epoch.max(), 0.02, "a constant prediction", color=INK2, ha="right",
            va="bottom", fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean explained deviance\nover the head's 7 fields")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Run 1's created-objects head: explained deviance per epoch, selection "
                 "halves", loc="left")
    fig.tight_layout()
    save(fig, "created-objects-deviance")


def card_disjoint_loss() -> None:
    """The card-disjoint loss split into the per-entity fields' terms and the rest."""
    table = epochs()
    fields = table["card-disjoint_field_terms"]
    rest = table["card-disjoint_loss"] - fields
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(table.epoch, table["card-disjoint_loss"], color=INK2, lw=1.6, label="total")
    ax.plot(table.epoch, fields, color=BLUE, lw=1.6, label="per-entity fields")
    ax.plot(table.epoch, rest, color=ORANGE, lw=1.6,
            label="record heads (verdict, created objects, global, value)")
    ax.set_ylim(0, 64)
    ax.set_xlabel("epoch")
    ax.set_ylabel("summed loss terms\n(each field's loss / its constant's)")
    ax.legend(frameon=False, loc="upper right", ncol=1)
    ax.set_title("Run 1's card-disjoint validation loss per epoch, by the outputs it sums",
                 loc="left")
    fig.tight_layout()
    save(fig, "card-disjoint-loss")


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


def main() -> None:
    use_probe_style()
    only = set(sys.argv[1:])
    for draw in (control_components, created_objects, card_disjoint_loss, linear_probes):
        if not only or draw.__name__ in only:
            draw()


if __name__ == "__main__":
    main()
