"""Draw the schematic diagrams of the gen-2 effect-model and knowledge-probe records.

    python scripts/effect_gen2_report/make_diagrams.py

Writes one PNG per diagram into ``experiments/2026-09-18-effect-model-gen2/charts/``,
beside the charts ``make_charts.py`` draws. The diagrams read no data: every box,
arrow and label is fixed in ``make_diagrams_parts/``, one module per diagram, from the
two records and the code under ``src/effects/``, so they are redrawn only when the model
or the collector changes. The diagrams feed the gen-2 record
(``experiments/2026-09-18-effect-model-gen2-improvements-design.md``), and the first two
the knowledge-probes record (``experiments/2026-09-19-effect-knowledge-probes-design.md``)
too; their labels state those records' design.
"""

from __future__ import annotations

from chart_style import draw_requested
from make_diagrams_parts.combat_step import combat_step
from make_diagrams_parts.design_changes import design_changes
from make_diagrams_parts.encoder_reads import encoder_reads
from make_diagrams_parts.model import model_and_probes
from make_diagrams_parts.noise_shapes import noise_shapes
from make_diagrams_parts.strata import validation_strata


def main() -> None:
    """Draw every diagram, or only the ones named on the command line."""
    draw_requested([model_and_probes, validation_strata, combat_step, encoder_reads,
                    noise_shapes, design_changes])


if __name__ == "__main__":
    main()
