"""Measure each training step's peak GPU memory against its estimate, to
calibrate ``train-effect-model --halve-steps-over-gib``.

Builds the trainer's run over a curated corpus (the same encoder and effect
predictor, compiled on CUDA, the optimizer and the averaged weights, the
per-process cap at the trainer's ``CUDA_MEMORY_FRACTION`` set before anything
is allocated) and prepares the first ``--steps-per-shard`` training steps of
each ``--shard`` whole, as an epoch past the curriculum switch prepares them
(``StepPreparer.shard_steps``, the full field set). Each step runs as the
trainer runs it: forward and losses under bf16 autocast, backward, the
per-group clip and an optimizer step at a learning rate of 0, so the weights
never move. The allocator's peak is reset before each step and read after it.

Writes ``step_memory.csv`` (one row per step: its memory drivers, its estimate
in GiB, its peak allocated and reserved memory in GiB, the memory allocated
before it, and whether it ran out of memory: a step that does is recorded
and passed over) and ``step_memory.json``: a least-squares line of the peak
allocated against the estimate over the steps past ``--warmup`` (the first
steps compile), a fit against each driver, and the ``--halve-steps-over-gib`` that
keeps the line, shifted up by the largest step above it, at ``--target-share``
of the cap.

    python -u scripts/measure_step_memory.py --corpus CORPUS \\
        --shard CORPUS/training/shard-00001.jsonl.gz --cards-folder CARDS \\
        --cards-folder TOKENS --altered-card-scripts ALTERED --vocab-path VOCAB \\
        --keyword-definitions KEYWORDS --output REPORT_DIR

``--device cpu`` exists for a smoke test with the CUDA memory calls stubbed;
it measures nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from effects.application.run_context import RunContext, build_run, preparer_settings
from effects.application.step_loss import LossRequest, StepLossComputer
from effects.application.step_memory import EncoderShape, StepSize
from effects.application.step_preparation import ShardTask, StepPreparer, StepReady
from effects.application.train_effect_model import (
    CorpusFacts,
    RunSpec,
    TrainEffectModelConfig,
    with_altered_card_scripts,
)
from effects.application.training_loop import CUDA_MEMORY_FRACTION, RELEASE_AT
from effects.application.training_schedule import MAX_GRAD_NORM
from effects.infrastructure.corpus_store import CorpusStore
from effects.infrastructure.shard_io import load_shard
from price_predictor.infrastructure.run_manifest import ScriptRun, run_script
from price_predictor.infrastructure.torch_training import clip_per_group

GIB = 2.0 ** 30
CSV_NAME = "step_memory.csv"
JSON_NAME = "step_memory.json"


@dataclass(frozen=True)
class CudaMemory:
    """The allocator's counters for ``device``: host-side, no device sync."""

    device: torch.device

    def cap(self) -> float:
        """The per-process cap the trainer sets, in bytes."""
        return CUDA_MEMORY_FRACTION * torch.cuda.get_device_properties(self.device).total_memory

    def start_step(self) -> int:
        """Reset the peaks; the bytes allocated now."""
        torch.cuda.reset_peak_memory_stats(self.device)
        return torch.cuda.memory_allocated(self.device)

    def peaks(self) -> tuple[int, int]:
        stats = torch.cuda.memory_stats(self.device)
        return stats["allocated_bytes.all.peak"], stats["reserved_bytes.all.peak"]

    def after_shard(self) -> None:
        """The trainer's hand-back of unused memory past ``RELEASE_AT``."""
        if torch.cuda.memory_reserved(self.device) > RELEASE_AT * self.cap():
            torch.cuda.empty_cache()

    def after_out_of_memory(self) -> None:
        """Every block the failed step left back to the driver."""
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class MeasuredRun:
    """The trainer's run, its device half and the field set its steps train."""

    run: RunContext
    losses: StepLossComputer
    fields: tuple


def open_run(args: argparse.Namespace, device: torch.device) -> MeasuredRun:
    """The run ``train-effect-model`` builds over ``args.corpus`` with
    ``args``' encoder shape, batch size and seed."""
    manifest = CorpusStore(args.corpus).load()
    config = with_altered_card_scripts(TrainEffectModelConfig.unpathed(
        corpus=str(args.corpus), cards_folders=tuple(args.cards_folder),
        altered_card_scripts=args.altered_card_scripts, vocab_path=args.vocab_path,
        keyword_definitions=args.keyword_definitions, batch_size=args.batch_size,
        seed=args.seed, prefetch_workers=0, encoder_layers=args.encoder_layers,
        encoder_d_model=args.encoder_d_model,
    ), manifest)
    spec = RunSpec(config, CorpusFacts.of(manifest), args.seed)
    run = build_run(spec, StepPreparer(preparer_settings(spec)), device=device)
    return ready_to_measure(run, device)


def ready_to_measure(run: RunContext, device: torch.device) -> MeasuredRun:
    """``run`` ready to measure: the averaged weights on the device, as in a
    run past the average's start, and the learning rate at 0."""
    run.average.at_epoch_end(run.average.start)
    for group in run.optimizer.param_groups:
        group["lr"] = 0.0
    return MeasuredRun(run, StepLossComputer(run.spec.config, device), run.fields[max(run.fields)])


def _train(measured_run: MeasuredRun, ready: StepReady, step: int) -> None:
    """One step as the trainer takes it at ``--grad-accum 1``."""
    run = measured_run.run
    computed = measured_run.losses.device_loss(
        ready.prepared, run, run.training, LossRequest(step=step))
    computed.total.backward()
    clip_per_group(run.optimizer, max_norm=MAX_GRAD_NORM, read=False)
    run.optimizer.step()
    run.optimizer.zero_grad(set_to_none=True)


def _fits(measured_run: MeasuredRun, ready: StepReady, step: int, memory: CudaMemory) -> bool:
    """Whether the step trained under the cap: a step that runs out of memory
    is the measurement's point, recorded and passed over."""
    try:
        _train(measured_run, ready, step)
    except torch.OutOfMemoryError:
        pass
    else:
        return True
    # Out of the except block, so its traceback no longer holds the graph.
    measured_run.run.optimizer.zero_grad(set_to_none=True)
    memory.after_out_of_memory()
    return False


@dataclass(frozen=True)
class MeasuredShards:
    """The shards to measure, the steps read from each, and how many of the
    first steps are warm-up (they compile)."""

    shards: list[Path]
    steps_per_shard: int
    warmup: int


def _step_row(measured_run: MeasuredRun, ready: StepReady, step: int, memory: CudaMemory) -> dict:
    """One step trained and measured: its drivers, estimate and peaks, and
    whether it ran out of memory."""
    before = memory.start_step()
    fitted = _fits(measured_run, ready, step, memory)
    allocated, reserved = memory.peaks()
    size = StepSize.of(ready.prepared)
    encoder = EncoderShape.of(measured_run.run.spec.config)
    return {
        "step": step, "records": int(ready.prepared.targets.mask.shape[0]),
        **size.terms(), "estimate_gib": size.estimate(encoder),
        "before_gib": before / GIB, "peak_allocated_gib": allocated / GIB,
        "peak_reserved_gib": reserved / GIB, "out_of_memory": not fitted,
    }


def measure_steps(measured_run: MeasuredRun, plan: MeasuredShards,
                  memory: CudaMemory) -> list[dict]:
    """One row per step of each shard: its drivers, estimate and peaks, and
    whether it ran out of memory (its peak then the allocator's at the
    failure, short of what the step needs)."""
    rows = []
    preparer = measured_run.run.preparer
    for position, shard in enumerate(plan.shards, start=1):
        task = ShardTask(shard=shard, epoch=1, position=position, budget=plan.steps_per_shard,
                         fields=measured_run.fields)
        started = time.perf_counter()
        pin = memory.device.type == "cuda"
        steps = preparer.shard_steps(task, load_shard(shard), pin=pin)
        for ready in (ready for ready in steps if isinstance(ready, StepReady)):
            row = _step_row(measured_run, ready, len(rows), memory)
            rows.append({"step": row.pop("step"), "shard": shard.name,
                         "warmup": len(rows) < plan.warmup, **row})
        memory.after_shard()
        print(f"{shard.name}: {plan.steps_per_shard} steps in "
              f"{time.perf_counter() - started:.0f}s, "
              f"largest peak so far {max(r['peak_allocated_gib'] for r in rows):.2f} GiB, "
              f"{sum(r['out_of_memory'] for r in rows)} out of memory",
              flush=True)
    return rows


def _line_fit(estimate: np.ndarray, peak: np.ndarray) -> dict:
    """The least-squares line of ``peak`` against ``estimate``, its r² and
    its largest residual."""
    slope, intercept = np.polyfit(estimate, peak, 1)
    residual = peak - (intercept + slope * estimate)
    total = float(((peak - peak.mean()) ** 2).sum())
    return {"intercept_gib": float(intercept), "slope": float(slope),
            "r_squared": 1.0 - float((residual ** 2).sum()) / total if total else None,
            "largest_residual_gib": float(residual.max())}


def _per_driver_fit(kept: list[dict], peak: np.ndarray) -> dict:
    """The least-squares fit of ``peak`` against each memory driver."""
    names = list(StepSize.__dataclass_fields__)
    terms = np.array([[row[name] for name in names] for row in kept], dtype=float)
    coefficients, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(kept)), terms]), peak, rcond=None)
    return {"intercept_gib": float(coefficients[0]),
            "bytes_per_unit": {name: float(value) * GIB for name, value
                               in zip(names, coefficients[1:])}}


def _smallest(values: list[float]) -> float | None:
    return min(values) if values else None


def fit(rows: list[dict], *, cap_gib: float, target_share: float) -> dict:
    """The line of peak allocated against the estimate over the steps past
    warm-up that fit under the cap, a fit against each driver, and the
    threshold that keeps the line, shifted up by its largest residual, at
    ``target_share`` of the cap; with the estimates of the steps that ran out
    of memory, all of which the threshold should split."""
    failed = [row["estimate_gib"] for row in rows if row["out_of_memory"]]
    kept = [row for row in rows if not row["warmup"] and not row["out_of_memory"]]
    estimate = np.array([row["estimate_gib"] for row in kept])
    peak = np.array([row["peak_allocated_gib"] for row in kept])
    line = _line_fit(estimate, peak)
    target = target_share * cap_gib
    intercept, slope, margin = line["intercept_gib"], line["slope"], line["largest_residual_gib"]
    return {
        "steps": len(kept),
        "cap_gib": cap_gib,
        "target_share": target_share,
        "line": line,
        "per_driver_fit": _per_driver_fit(kept, peak),
        "largest_estimate_gib": float(estimate.max()),
        "largest_peak_allocated_gib": float(peak.max()),
        "largest_peak_reserved_gib": max(row["peak_reserved_gib"] for row in kept),
        "out_of_memory_steps": len(failed),
        "smallest_out_of_memory_estimate_gib": _smallest(failed),
        "halve_steps_over_gib": (target - intercept - margin) / slope,
        "halve_steps_over_gib_line_only": (target - intercept) / slope,
    }


def with_split_share(summary: dict, rows: list[dict]) -> dict:
    """``summary`` with the share of the measured steps its threshold splits."""
    kept = [row for row in rows if not row["warmup"]]
    split = sum(row["estimate_gib"] > summary["halve_steps_over_gib"] for row in kept)
    return {**summary, "split_share": split / len(kept)}


def write_outputs(output: Path, rows: list[dict], summary: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / CSV_NAME).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / JSON_NAME).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--shard", type=Path, nargs="+", required=True,
                        help="training shards of --corpus, each read for --steps-per-shard steps")
    parser.add_argument("--cards-folder", type=Path, action="append", required=True)
    parser.add_argument("--altered-card-scripts", type=Path, required=True)
    parser.add_argument("--vocab-path", type=Path, required=True)
    parser.add_argument("--keyword-definitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps-per-shard", type=int, default=64,
                        help="steps per shard; 64 of 32 records is a 2,000-record shard once "
                             "(default: %(default)s)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="first steps left out of the fit: they compile (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-layers", type=int,
                        default=TrainEffectModelConfig.encoder_layers,
                        help="the encoder depth of the run to calibrate for (default: %(default)s)")
    parser.add_argument("--encoder-d-model", type=int,
                        default=TrainEffectModelConfig.encoder_d_model,
                        help="the encoder width of the run to calibrate for (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-share", type=float, default=0.85,
                        help="share of the cap the threshold aims the peak at "
                             "(default: %(default)s)")
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_script(args.output, lambda: _run(args), ScriptRun(
        script=__file__, argv=argv,
        inputs=[args.corpus, *args.shard, *args.cards_folder, args.altered_card_scripts,
                args.vocab_path, args.keyword_definitions],
    ))


def _run(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    if device.type == "cuda":
        # Before anything is allocated, as the trainer does.
        torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION)
    memory = CudaMemory(device)
    measured_run = open_run(args, device)
    rows = measure_steps(measured_run, MeasuredShards(list(args.shard), args.steps_per_shard,
                                                      args.warmup), memory)
    summary = with_split_share(fit(rows, cap_gib=memory.cap() / GIB,
                                   target_share=args.target_share), rows)
    write_outputs(args.output, rows, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
