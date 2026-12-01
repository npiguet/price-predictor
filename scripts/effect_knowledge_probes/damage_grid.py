"""Predicted death of a damage spell's target, damage 1..8 x toughness 1..8, averaged over records.

    python scripts/effect_knowledge_probes/damage_grid.py CHECKPOINT [--source SOURCE]

Each cell edits the acting text's ``NumDmg$`` through the batcher's text memo, as the
damage sweep does, and the target's toughness, as the toughness sweep does, and reads
the target's predicted death (``halves.grid_predictions``, the cells the probing run
scores).

``--source validation`` (the default) reads the records the selection set froze for the
damage grid, in ``--half`` (reporting by default) of both validation strata.
``--source training`` uses training records that qualify for lethality copies (FR-063e)
with a literal amount: the grid then reads the model on the very records its copies were
drawn from, so a soft diagonal there is a fault of fit rather than of generalization.
``--source card-disjoint`` takes qualifying records from the held-out stratum, the same
selection on texts no training card carries.
"""
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    # Run by path: put scripts/ on the path so the suite imports as a package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.markdown import print_table  # noqa: E402

from effect_knowledge_probes import common, record_walk  # noqa: E402
from effects.domain.grid_edits import VALUES, damage_target  # noqa: E402


def _options(parser) -> None:
    parser.add_argument("--source", choices=("validation", "training", "card-disjoint"),
                        default="validation")
    common.add_selection_options(
        parser, probe_set_help="where the corpus's selection set is (validation source)")


def _pairs(args, context) -> list:
    """``(record, entity)`` of the records the run reads."""
    from effect_knowledge_probes.selection import chosen_grid_records
    from effects.domain.damage_step_keywords import KeywordResolver

    if args.source == "validation":
        return [(record, entities[0])
                for record, entities in chosen_grid_records(context, "damage", args)]
    stratum = "training" if args.source == "training" else "card-disjoint"
    sidecars = context.sidecars()
    choose = damage_target(sidecars, KeywordResolver(sidecars).keywords_of)
    return record_walk.qualifying(
        context.stratum_shards(stratum)[:args.shards], choose, args.records, per_game=None)


def main() -> None:
    from effect_knowledge_probes import halves

    args, context = common.grid_run(__doc__, records=40, options=_options)
    pairs = _pairs(args, context)
    records = [record for record, _ in pairs]
    probe_model = context.model(records)
    common.heading(args, context, f"{len(pairs)} {args.source} records")
    grid = np.zeros((len(VALUES), len(VALUES)))
    for record, entity in pairs:
        grid += np.reshape(halves.grid_predictions(probe_model, "damage", record, (entity,)),
                           grid.shape)
    grid /= max(len(pairs), 1)
    print_table(["damage \\ toughness", *VALUES],
                [[amount, *(f"{v:.2f}" for v in row)] for amount, row in zip(VALUES, grid)],
                "l" + "r" * len(VALUES))


if __name__ == "__main__":
    main()
