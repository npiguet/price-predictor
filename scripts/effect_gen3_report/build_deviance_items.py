"""Collect a gen-3 training run's control-score deviance items, for every checkpoint it kept.

    python scripts/effect_gen3_report/build_deviance_items.py TRAINING_RUN_DIR \
        --probe-set-dir DIR

A training run logs its control score's explained deviance per epoch as one
mean per head and stratum ("deviance by head"). This rescores every
checkpoint the run kept (its timestamped best checkpoints and ``epochs/``) on
the selection half of the frozen selection set, the half the run scored, and
keeps every item: each per-entity field and each record head's term the
control score reads, with its explained deviance as the control score clips it
(at −1 below).

The deviance sample is prepared once, through the last checkpoint's batcher
(the tokenizer and layout never change within a run), with every field
active; each checkpoint's weights are scored over it.

Writes ``deviance-items.csv`` beside the gen-3 record: one row per run, epoch,
stratum and item; an epoch saved twice (a best checkpoint and its ``epochs/``
copy) is scored once; other runs' rows are kept.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effect_gen3_report.build_run_data import write_rows  # noqa: E402
from effect_gen3_report.build_validation_terms import checkpoints  # noqa: E402


def item_rows(epoch: int, items: dict[str, dict[str, float]]) -> list[dict]:
    """``stratum -> item -> explained deviance`` as one row per item."""
    return [{"epoch": epoch, "stratum": stratum, "item": item, "explained": round(value, 6)}
            for stratum, by_item in sorted(items.items())
            for item, value in sorted(by_item.items())]


def main() -> None:
    import torch
    from effect_knowledge_probes.common import probe_context

    from effects.application.control_score import (
        CHECKPOINT_FIELDS,
        CheckpointPreparer,
        ControlFlags,
        ControlScorer,
        FrozenSelection,
    )
    from effects.application.control_stratum import HalfScope, ScoringSource
    from effects.application.freeze_selection_set import stratum_reader
    from effects.application.model_loading import load_model
    from effects.application.record_forward import RecordForward
    from effects.application.step_loss import StepLossComputer
    from effects.application.train_effect_model import TrainEffectModelConfig
    from effects.domain.selection_set import load_selection_set, selection_set_path
    from effects.domain.strata import Half
    from effects.infrastructure.effect_model_store import (
        inference_files,
        load_effect_checkpoint,
        load_weights,
    )

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("training_run", type=Path)
    parser.add_argument("--probe-set-dir", type=Path, required=True,
                        help="the directory holding the corpus's frozen selection set")
    args = parser.parse_args()
    paths = checkpoints(args.training_run)
    context = probe_context(paths[-1])
    selection = load_selection_set(selection_set_path(args.probe_set_dir, context.corpus_digest),
                                   context.corpus_digest)
    loaded = load_model(context.checkpoint, files=inference_files(context.checkpoint),
                        sidecars=context.sidecars())
    scored = context.checkpoint.scored_under()
    flags = ControlFlags(scored.mask, scored.stratum_weight, scored.deviance_floor)
    batcher = loaded.batcher()
    rule_outputs = context.manifest.effective_rule_outputs
    preparer = CheckpointPreparer(batcher, mask=flags.mask or "hard", rule_outputs=rule_outputs)
    source = ScoringSource(preparer, [CHECKPOINT_FIELDS], rule_outputs)
    readers = {stratum: stratum_reader(context.stratum_shards(stratum))
               for stratum in selection.halves}
    scorer = ControlScorer.prepare(
        FrozenSelection(selection, readers), source, flags,
        HalfScope(str(Half.SELECTION), ("deviance",), strict=False))
    losses = StepLossComputer(TrainEffectModelConfig.unpathed(), loaded.device)
    rows, seen = [], set()
    with torch.no_grad():
        for number, path in enumerate(paths, 1):
            saved = load_effect_checkpoint(path)
            if saved.epoch in seen:
                # A best checkpoint saved again under epochs/.
                continue
            seen.add(saved.epoch)
            encoder, predictor = load_weights(saved, loaded.device)
            forward = RecordForward(encoder, predictor, batcher.materializer)
            score = scorer.epoch(forward, losses, CHECKPOINT_FIELDS)
            rows += item_rows(saved.epoch, {name: dict(stratum.items["deviance"])
                                            for name, stratum in score.strata.items()})
            print(f"[{number}/{len(paths)}] epoch {saved.epoch}", flush=True)
    write_rows("deviance-items.csv", args.training_run.name, rows)


if __name__ == "__main__":
    main()
