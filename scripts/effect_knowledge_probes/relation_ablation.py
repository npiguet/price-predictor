"""What a checkpoint's relations are worth: the reporting half's control score with them removed.

    python scripts/effect_knowledge_probes/relation_ablation.py CHECKPOINT
        --probe-set-dir DIR --output DIR [--families attached_to,blocks,...]

A relation is a typed link from one slot of a record to another ("attached
to", "blocks", "targets"). It acts only through its type's rows of each trunk
layer's relation key and value tables: the first adds to the attention score
between the two slots, the second to what one reads from the other. Zeroing a
type's rows is the same as removing every link of that type from every record.

This scores the reporting half of both validation strata through the control
score's scorer, as ``evaluate-effect-model`` does, under these variants:

==============  ===========================================================
as trained      every relation as the checkpoint learnt it
no relations    every relation type's rows zeroed
<family>        one family's rows zeroed, both directions (``targets``: every
                target index), the rest as trained
==============  ===========================================================

The records are read and prepared once; each variant is one more scoring
pass over them (about three minutes for run 1). A family no prepared record
links is listed and not scored. Writes ``relation_ablation.md`` (each
variant's components and score, and the items each family moves most) and
``relation_ablation.csv`` (every item of every variant).

Nothing here does work at import time.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AS_TRAINED, NO_RELATIONS = "as trained", "no relations"
#: How many of a family's most moved items the report lists.
TOP_ITEMS = 5


def family_of(type_name: str) -> str:
    """``attached_to:forward`` → ``attached_to``; ``targets_2:reverse`` → ``targets``."""
    head = type_name.split(":", 1)[0]
    return "targets" if head.startswith("targets_") else head


def family_types(families) -> dict[str, list[int]]:
    """Each family's rows in the relation tables, in ``families`` order."""
    from effects.domain.relation_types import RELATION_TYPES

    rows: dict[str, list[int]] = {family: [] for family in families}
    for index, name in enumerate(RELATION_TYPES):
        if family_of(name) in rows:
            rows[family_of(name)].append(index)
    return rows


def relation_layers(module) -> list:
    from effects.domain.relation_attention import RelationEncoderLayer

    return [layer for layer in module.modules() if isinstance(layer, RelationEncoderLayer)]


@contextmanager
def zeroed(module, types: list[int]):
    """``module``'s relation key and value rows of ``types`` zeroed, restored on exit."""
    import torch

    layers = relation_layers(module)
    saved = [(layer.rel_k.detach().clone(), layer.rel_v.detach().clone()) for layer in layers]
    try:
        with torch.no_grad():
            for layer in layers:
                layer.rel_k[:, types] = 0
                layer.rel_v[:, types] = 0
        yield module
    finally:
        with torch.no_grad():
            for layer, (keys, values) in zip(layers, saved):
                layer.rel_k.copy_(keys)
                layer.rel_v.copy_(values)


def linked_types(scorer) -> Counter:
    """How many links of each relation type the prepared records hold: each
    chunk's batch is a prepared batch, its links in ``inputs.relations``, kept
    packed on the host, so unpacked first."""
    from effects.application.host_cache import unpack

    counts: Counter = Counter()
    for cache in scorer.strata.values():
        for chunk in cache.chunks:
            relations = unpack(chunk.batch.inputs.relations)
            if relations is not None and relations.numel():
                counts.update(relations[:, 3].tolist())
    return counts


def item_rows(variant: str, score) -> list[dict]:
    """Every item, component and stratum score of one variant's control score."""
    rows = []
    for stratum, result in sorted(score.strata.items()):
        rows.append({"variant": variant, "stratum": stratum, "component": "summary",
                     "item": "score", "value": result.score})
        for component, value in result.components.items():
            rows.append({"variant": variant, "stratum": stratum, "component": "summary",
                         "item": component, "value": value})
        for component, items in result.items.items():
            rows += [{"variant": variant, "stratum": stratum, "component": component,
                      "item": item, "value": value} for item, value in items.items()]
    return rows


def summary_table(table):
    """One row per variant: each stratum's four components and score, and the
    change in the mean of the two strata's scores against ``as trained``."""
    summary = table[table.component == "summary"].pivot_table(
        index="variant", columns=["stratum", "item"], values="value", sort=False)
    summary.columns = [f"{stratum} {item}" for stratum, item in summary.columns]
    scores = summary[[c for c in summary.columns if c.endswith(" score")]].mean(axis=1)
    summary["change in mean score"] = scores - scores.get(AS_TRAINED)
    return summary.reset_index()


def moved_items(table, top: int = TOP_ITEMS):
    """Per variant, the ``top`` items whose score falls most against ``as trained``."""
    import pandas as pd

    items = table[table.component != "summary"]
    base = items[items.variant == AS_TRAINED].set_index(["stratum", "component", "item"]).value
    rows = []
    for variant, group in items[items.variant != AS_TRAINED].groupby("variant", sort=False):
        change = group.set_index(["stratum", "component", "item"]).value - base
        for (stratum, component, item), value in change.nsmallest(top).items():
            rows.append({"variant": variant, "stratum": stratum, "component": component,
                         "item": item, "as trained": base[(stratum, component, item)],
                         "change": value})
    return pd.DataFrame(rows)


def _markdown(frame, title: str) -> list[str]:
    def cell(value) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [f"## {title}", "", "| " + " | ".join(frame.columns) + " |",
             "|" + "|".join("---" for _ in frame.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |"
              for row in frame.itertuples(index=False)]
    return [*lines, ""]


def write_report(table, out: Path, unlinked: list[str], heading: str) -> None:
    table.to_csv(out / "relation_ablation.csv", index=False)
    lines = [f"# Relation ablation: {heading}", ""]
    if unlinked:
        lines += [f"Not scored, no prepared record links them: {', '.join(unlinked)}.", ""]
    lines += _markdown(summary_table(table), "Reporting half per variant")
    lines += _markdown(moved_items(table), f"The {TOP_ITEMS} items each variant lowers most")
    (out / "relation_ablation.md").write_text("\n".join(lines), encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--probe-set-dir", type=Path, required=True,
                        help="where the corpus's selection set is (the training run's "
                             "--reports-dir)")
    parser.add_argument("--output", type=Path, required=True, help="the report directory")
    parser.add_argument("--families", type=lambda s: [f.strip() for f in s.split(",") if f],
                        default=None, help="comma list of relation families (default all)")
    parser.add_argument("--corpus", type=Path, default=None,
                        help="curated corpus; default the checkpoint's recorded one")
    return parser


def _scorer(context, selection, batcher, flags):
    """The control score's scorer over the reporting half, prepared once."""
    from effects.application.control_score import (
        CHECKPOINT_FIELDS,
        CheckpointPreparer,
        ControlScorer,
        FrozenSelection,
    )
    from effects.application.control_stratum import HalfScope, ScoringSource
    from effects.application.freeze_selection_set import stratum_reader
    from effects.domain.grid_edits import GridEdits
    from effects.domain.strata import Half

    rule_outputs = context.manifest.effective_rule_outputs
    preparer = CheckpointPreparer(batcher, mask=flags.mask or "hard",
                                  rule_outputs=rule_outputs)
    source = ScoringSource(preparer, [CHECKPOINT_FIELDS], rule_outputs,
                           editor=GridEdits(preparer.scoring_batcher()))
    readers = {stratum: stratum_reader(context.stratum_shards(stratum))
               for stratum in selection.halves}
    scope = HalfScope(str(Half.REPORTING), strict=False)
    return ControlScorer.prepare(FrozenSelection(selection, readers), source, flags, scope)


def run(args: argparse.Namespace) -> int:
    import pandas as pd
    import torch

    from effect_knowledge_probes.common import probe_context
    from effects.application.control_score import CHECKPOINT_FIELDS, ControlFlags
    from effects.application.model_loading import load_model
    from effects.application.record_forward import RecordForward
    from effects.application.step_loss import StepLossComputer
    from effects.application.train_effect_model import TrainEffectModelConfig
    from effects.domain.relation_types import FAMILIES, RELATION_TYPES
    from effects.domain.selection_set import load_selection_set, selection_set_path
    from effects.infrastructure.effect_model_store import inference_files

    context = probe_context(args.checkpoint, corpus=args.corpus)
    checkpoint = context.checkpoint
    selection = load_selection_set(selection_set_path(args.probe_set_dir, context.corpus_digest),
                                   context.corpus_digest)
    loaded = load_model(checkpoint, files=inference_files(checkpoint),
                        sidecars=context.sidecars())
    scored = checkpoint.scored_under()
    flags = ControlFlags(scored.mask, scored.stratum_weight, scored.deviance_floor)
    print("preparing the reporting half", flush=True)
    batcher = loaded.batcher()
    scorer = _scorer(context, selection, batcher, flags)
    forward = RecordForward(loaded.encoder, loaded.predictor, batcher.materializer)
    losses = StepLossComputer(TrainEffectModelConfig.unpathed(), loaded.device)
    links = linked_types(scorer)
    rows_of = family_types(args.families or FAMILIES)
    unlinked = [f for f, rows in rows_of.items() if not any(links[r] for r in rows)]
    variants = [(AS_TRAINED, []), (NO_RELATIONS, list(range(len(RELATION_TYPES))))]
    variants += [(family, rows) for family, rows in rows_of.items() if family not in unlinked]
    print(f"{sum(links.values())} links over {len(links)} relation types; "
          f"{len(variants)} variants to score", flush=True)
    rows = []
    with torch.no_grad():
        for number, (variant, types) in enumerate(variants, 1):
            with zeroed(loaded.predictor, types):
                score = scorer.epoch(forward, losses, CHECKPOINT_FIELDS)
            print(f"[{number}/{len(variants)}] {variant}: control {score.control:.4f}", flush=True)
            rows += item_rows(variant, score)
            write_report(pd.DataFrame(rows), args.output, unlinked,
                         f"{args.checkpoint} (epoch {checkpoint.epoch})")
    return 0


def main() -> None:
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    args = _parser().parse_args()
    # The scorer reports its preparation through logging: shards read, records prepared.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args.output.mkdir(parents=True, exist_ok=True)
    raise SystemExit(run_script(args.output, lambda: run(args), ScriptRun(
        script=__file__, inputs=[args.checkpoint, args.probe_set_dir, args.corpus])))


if __name__ == "__main__":
    main()
