"""Collect a gen-3 training run's validation loss term by term, for every checkpoint it kept.

    python scripts/effect_gen3_report/build_validation_terms.py TRAINING_RUN_DIR

A training run logs its validation loss per epoch as one total per stratum, and
each record head's explained deviance as one mean. This rescores every
checkpoint the run kept (its timestamped best checkpoints and ``epochs/``) on
the corpus's two validation samples, the records the run's epoch lines were
scored on, and keeps every term: each per-entity field, and each record head's
terms (``verdict.can_play``, ``created_objects.present``, ...). Each term's
loss is set beside the loss of the best constant prediction on the same sample,
so ``1 − loss / constant`` is its explained deviance, and beside the
denominator the run divides it by (its constant's loss on the run's startup
sample, never below the deviance floor), so ``loss / denominator`` is its share
of the logged validation loss. Each pass's ``total`` row is that loss itself,
the number an epoch line prints.

The steps are prepared once, through the first checkpoint's batcher (the
tokenizer and layout never change within a run), with every field active, and
each checkpoint's weights are scored over them. An epoch line scored the field
set active at that epoch, so a term may appear here before it joined the run's
loss.

Writes ``validation-terms.csv`` beside the gen-3 record: one row per run,
epoch, stratum and term whose constant's loss is above zero, with the loss,
the constant's loss (both in nats per record), the denominator and the share;
the terms the sample never varies summed into one ``<head>.unvaried`` row per
head; an epoch saved twice (a best checkpoint and its ``epochs/`` copy) is
scored once; other runs' rows are kept.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effect_gen3_report.build_run_data import write_rows  # noqa: E402

if TYPE_CHECKING:
    from effects.domain.loss_denominators import LossDenominators

#: The fixed validation samples, as the corpus writes them.
SAMPLES = ("card-disjoint", "game-disjoint")


def checkpoints(run_dir: Path) -> list[Path]:
    """The run's kept checkpoints, timestamped best ones and ``epochs/``; the
    rolling ``latest``, ``resume`` and ``*-best`` copies left out."""
    stamped = sorted(path for path in run_dir.glob("[0-9]*-[0-9]*.pt"))
    return [*stamped, *sorted((run_dir / "epochs").glob("epoch-*.pt"))]


def by_term(by_head: dict[str, dict[str, float]]) -> dict[str, float]:
    """``head -> term -> value`` keyed as the loss parts name terms: a
    per-entity field by its name, a record head's as ``<head>.<term>``."""
    from effects.domain.loss_floor import PER_ENTITY

    return {term if head == PER_ENTITY else f"{head}.{term}": value
            for head, terms in by_head.items() for term, value in terms.items()}


def head_of(term: str) -> str:
    """The head a term belongs to: a record head's terms are ``<head>.<term>``,
    a per-entity field is its bare name."""
    return term.split(".", 1)[0] if "." in term else "per_entity"


def term_rows(stratum: str, epoch: int, total: float, losses: dict[str, float],
              constants: dict[str, float], denominators: LossDenominators) -> list[dict]:
    """The pass's ``total``; one row per term whose constant's loss on the
    sample is above zero; and per head, one ``<head>.unvaried`` row summing
    the terms the sample never varies, whose loss still counts in the total.
    The ``share`` column of every row but the total sums to the total."""
    divide = by_term(denominators.values)
    rows = [{"epoch": epoch, "stratum": stratum, "term": "total", "loss": round(total, 6),
             "constant": "", "denominator": "", "share": round(total, 6)}]
    unvaried: dict[str, list[float]] = {}
    for term, loss in sorted(losses.items()):
        denominator = divide.get(term, denominators.floor)
        if constants.get(term, 0) > 0:
            rows.append({"epoch": epoch, "stratum": stratum, "term": term,
                         "loss": round(loss, 6), "constant": round(constants[term], 6),
                         "denominator": round(denominator, 6),
                         "share": round(loss / denominator, 6)})
        else:
            summed = unvaried.setdefault(head_of(term), [0.0, 0.0])
            summed[0] += loss
            summed[1] += loss / denominator
    return rows + [{"epoch": epoch, "stratum": stratum, "term": f"{head}.unvaried",
                    "loss": round(loss, 6), "constant": 0.0, "denominator": "",
                    "share": round(share, 6)}
                   for head, (loss, share) in sorted(unvaried.items())]


def main() -> None:
    import torch
    from effect_knowledge_probes.common import probe_context

    from effects.application.control_score import CHECKPOINT_FIELDS, CheckpointPreparer
    from effects.application.model_loading import load_model
    from effects.application.record_forward import RecordForward
    from effects.application.step_loss import StepLossComputer
    from effects.application.train_effect_model import TrainEffectModelConfig
    from effects.application.validation_pass import (
        FieldParts,
        KeptTargets,
        StepScoring,
        score_steps,
        staged_for,
    )
    from effects.domain.loss_denominators import LossDenominators
    from effects.domain.loss_floor import constant_predictor_losses
    from effects.infrastructure.effect_model_store import (
        inference_files,
        load_effect_checkpoint,
        load_weights,
    )
    from effects.infrastructure.shard_io import load_shard

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("training_run", type=Path)
    args = parser.parse_args()
    paths = checkpoints(args.training_run)
    context = probe_context(paths[-1])
    loaded = load_model(context.checkpoint, files=inference_files(context.checkpoint),
                        sidecars=context.sidecars())
    batcher = loaded.batcher()
    preparer = CheckpointPreparer(batcher, mask=context.checkpoint.scored_under().mask or "hard",
                                  rule_outputs=context.manifest.effective_rule_outputs)
    config = TrainEffectModelConfig.unpathed()
    size = config.batch_size
    losses = StepLossComputer(config, loaded.device)
    # The run divides by one set of numbers, saved in every checkpoint (FR-062).
    denominators = LossDenominators.from_dict(context.checkpoint.loss_denominators)
    losses.use_denominators(denominators)
    steps, constants = {}, {}
    for stratum in SAMPLES:
        records = load_shard(context.corpus / "validation" / "samples" / f"{stratum}.jsonl.gz")
        steps[stratum] = [staged_for(preparer.prepare_scoring_step(records[i:i + size],
                                                                   CHECKPOINT_FIELDS),
                                     loaded.device)
                          for i in range(0, len(records), size)]
        kept = KeptTargets()
        score_steps(steps[stratum], StepScoring(RecordForward(loaded.encoder, loaded.predictor,
                                                  batcher.materializer), losses, loaded.device),
                    (kept,))
        constants[stratum] = by_term(constant_predictor_losses(kept.sample,
                                                               fields=CHECKPOINT_FIELDS))
        print(f"{stratum}: {len(records)} records in {len(steps[stratum])} steps", flush=True)
    rows, seen = [], set()
    with torch.no_grad():
        for number, path in enumerate(paths, 1):
            saved = load_effect_checkpoint(path)
            if saved.epoch in seen:
                # A best checkpoint saved again under epochs/.
                continue
            seen.add(saved.epoch)
            encoder, predictor = load_weights(saved, loaded.device)
            encoder.eval()
            predictor.eval()
            forward = RecordForward(encoder, predictor, batcher.materializer)
            for stratum in SAMPLES:
                parts = FieldParts(heads=True)
                total = score_steps(steps[stratum], StepScoring(forward, losses, loaded.device),
                                    (parts,))
                rows += term_rows(stratum, saved.epoch, total, parts.means(),
                                  constants[stratum], denominators)
            print(f"[{number}/{len(paths)}] epoch {saved.epoch}", flush=True)
    write_rows("validation-terms.csv", args.training_run.name, rows)


if __name__ == "__main__":
    main()
