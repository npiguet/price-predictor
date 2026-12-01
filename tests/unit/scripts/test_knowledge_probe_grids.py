"""The knowledge probes' combat and evasion grids as the scripts read a model over them.

The grids themselves (which records qualify, the edits, the rule) are the
package's, ``effects.domain.grid_edits``; their tests are under
``tests/unit/effects/domain/test_grid_edits_*``.
"""

from __future__ import annotations

import numpy as np
from effect_knowledge_probes import combat_grid, common

from effects.domain.board_edits import BoardEdit
from effects.domain.grid_edits import PROTECTION_ROWS, evasion_cell
from tests.unit.effects.domain.grid_fixture_support import gen3_block_pair, one_on_one
from tests.unit.scripts.knowledge_probe_support import probabilities


def test_a_second_hit_grid_reads_only_boards_where_the_blocker_survived(records, monkeypatch):
    """Read at the blocker, the cells whose first hit is lethal are NaN;
    read at the attacker, a block whose attacker power reaches its
    blocker's toughness is left out (``grid_edits.Variant``)."""
    record, attacker, blocker = one_on_one(records)
    monkeypatch.setattr(combat_grid.common, "predict_all",
                        lambda model, cells, read: [0.5] * len(cells))
    variant = "attacker-double-strike-second-hit"
    grid, rule = combat_grid._mean_grids(None, [(record, attacker, blocker)],
                                         variant, "blocker")
    lethal = np.array([[p >= t for t in range(1, 9)] for p in range(1, 9)])
    assert np.array_equal(np.isnan(grid), lethal) and np.array_equal(np.isnan(rule), lethal)
    toughness = record.state.entity(blocker).pt.total[1]
    lethal_block = BoardEdit(record).set_power(attacker, toughness).record
    grid, _ = combat_grid._mean_grids(None, [(lethal_block, attacker, blocker)],
                                      variant, "attacker")
    assert not np.isnan(grid).any() and grid.max() == 0.0


def test_the_protection_rows_read_a_gen3_model(records, probe_model):
    from effect_knowledge_probes import readout

    record, attacker, blocker = gen3_block_pair(records)
    cells = [evasion_cell(record, (attacker, blocker), row, None)[0] for row in PROTECTION_ROWS]
    probabilities(common.predict(probe_model, cells, readout.at_card("may_block", blocker)))
