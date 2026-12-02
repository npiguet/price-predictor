"""Draw the charts of the gen-2 effect-model records from their CSV files.

    python scripts/effect_gen2_report/make_charts.py

Reads ``experiments/2026-09-18-effect-model-gen2/data/*.csv`` (written by
``build_data.py``) and writes one PNG per chart into the ``charts/`` folder beside
it. Every chart reads the CSVs alone, so the charts can be redrawn without the model
runs. Checkpoints or runs missing from the data are left out of each chart, which is
how the 256-wide runs join the charts as they land.

One visual language runs through every chart. The width of ``e`` is the colour (64
blue, 128 orange, 256 green) and nothing else. The stage of training is the lightness
plus a second channel: the marker shape for a point (arm ▲, A run ■, B run ●) and the
line style for a line (arm dotted, A run dashed, B run solid). A run's kept epoch is a
filled marker and its last epoch a hollow one. Arms trained without lethality copies
are grey.

The charts feed two records, the gen-2 record
(``experiments/2026-09-18-effect-model-gen2-improvements-design.md``) and the
knowledge-probes record (``experiments/2026-09-19-effect-knowledge-probes-design.md``);
each module of ``make_charts_parts`` names the one its charts appear in. Their titles state
those records' findings: a later record reuses the drawing functions with titles and
label offsets of its own. This script is the gen-2 configuration: it binds the gen-2
record's hand-placed label offsets to the two charts that take them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chart_style import draw_requested  # noqa: E402
from make_charts_parts.ablation import ablation, board_abilities, width_summary  # noqa: E402
from make_charts_parts.blocking import (  # noqa: E402
    colour_pips,
    evasion_grid,
    evasion_ranking,
    target_flips,
)
from make_charts_parts.combat import combat_grids, combat_keywords, gate2_heatmap  # noqa: E402
from make_charts_parts.corpus import lethal_hits, planned_block_labels, rule_families  # noqa: E402
from make_charts_parts.death_rule import (  # noqa: E402
    boundary_by_epoch,
    damage_grids,
    toughness_sweep_records,
)
from make_charts_parts.gains import e_over_random  # noqa: E402
from make_charts_parts.gen1_gap import gen1_vs_first_arm  # noqa: E402
from make_charts_parts.ladder import ladder  # noqa: E402
from make_charts_parts.line_probes import embedding_probes_gen1, line_properties  # noqa: E402
from make_charts_parts.loss_fields import loss_rise_by_field  # noqa: E402
from make_charts_parts.pilots import noise_pilot  # noqa: E402
from make_charts_parts.pings import ping_deaths, ping_gate_edits  # noqa: E402
from make_charts_parts.probes_vs_loss import draw_probes_vs_loss  # noqa: E402
from make_charts_parts.run_lineage import run_lineage  # noqa: E402
from make_charts_parts.scorecard import scorecard  # noqa: E402
from make_charts_parts.share_reliance import draw_share_vs_reliance  # noqa: E402
from make_charts_parts.sweeps import (  # noqa: E402
    damage_sweep,
    damage_sweep_triggered,
    other_sweeps,
)
from make_charts_parts.training import (  # noqa: E402
    field_explained,
    loss_noise,
    training_losses,
)
from make_charts_parts.zones import zone_amounts, zone_outcomes, zone_who  # noqa: E402

# ── the gen-2 record's chart configuration ─────────────────────────────────

#: probes-vs-loss's label offsets, ``(dx, dy, ha)`` in points per panel and checkpoint or
#: run, around the gen-2 record's crowded corners. A run's label sits beside its arrow's
#: midpoint.
PROBE_LABEL_OFFSETS = {
    ("card_disjoint", "e64"): (-8, 3, "right"),
    ("card_disjoint", "e128"): (-8, 0, "right"),
    ("card_disjoint", "e64 (earlier inputs)"): (-8, 0, "right"),
    ("card_disjoint", "e64-lethality"): (8, -3, "left"),
    ("card_disjoint", "e128-lethality"): (8, 0, "left"),
    ("card_disjoint", "e256-lethality"): (8, -6, "left"),
    ("card_disjoint", "A256 best"): (0, 10, "center"),
    ("card_disjoint", "A64"): (55, 8, "center"),
    ("card_disjoint", "B64"): (58, -9, "center"),
    ("card_disjoint", "B256"): (-4, 9, "center"),
    ("card_disjoint", "A128"): (12, 0, "left"),
    ("card_disjoint", "B128"): (-4, 9, "center"),
    ("game_disjoint", "e64"): (8, 4, "left"),
    ("game_disjoint", "e128"): (-8, 0, "right"),
    ("game_disjoint", "e64 (earlier inputs)"): (-8, 0, "right"),
    ("game_disjoint", "e64-lethality"): (8, 0, "left"),
    ("game_disjoint", "e128-lethality"): (8, -6, "left"),
    ("game_disjoint", "e256-lethality"): (-8, 0, "right"),
    ("game_disjoint", "A256 best"): (-8, 2, "right"),
    ("game_disjoint", "A64"): (10, 6, "left"),
    ("game_disjoint", "B64"): (0, 9, "center"),
    ("game_disjoint", "B256"): (-8, 6, "right"),
    ("game_disjoint", "A128"): (10, -2, "left"),
    ("game_disjoint", "B128"): (-10, 0, "right"),
}
#: share-vs-reliance's label offsets, ``(dx, dy, ha)`` in points, for the gen-2 record's
#: crowded medians.
SHARE_LABEL_OFFSETS = {"dies": (-30, 52, "center"), "affected": (60, -48, "left"),
                       "pt_until_end_of_turn": (40, -62, "left"),
                       "damage_taken": (95, 22, "left")}


def probes_vs_loss() -> None:
    """probes-vs-loss with the gen-2 record's label offsets."""
    draw_probes_vs_loss(PROBE_LABEL_OFFSETS)


def share_vs_reliance() -> None:
    """share-vs-reliance with the gen-2 record's label offsets."""
    draw_share_vs_reliance(SHARE_LABEL_OFFSETS)


def main() -> None:
    """Draw every chart, or only the ones named on the command line."""
    draw_requested([
        training_losses, loss_noise, probes_vs_loss, field_explained, damage_grids,
        toughness_sweep_records, boundary_by_epoch, damage_sweep, combat_grids,
        combat_keywords, gate2_heatmap, ladder, line_properties, board_abilities,
        ablation, width_summary, other_sweeps, evasion_grid, evasion_ranking,
        target_flips, colour_pips, zone_outcomes, zone_amounts, zone_who,
        run_lineage, scorecard, loss_rise_by_field, e_over_random, ping_gate_edits,
        planned_block_labels, damage_sweep_triggered, embedding_probes_gen1,
        gen1_vs_first_arm, share_vs_reliance, noise_pilot, ping_deaths, lethal_hits,
        rule_families])


if __name__ == "__main__":
    main()
