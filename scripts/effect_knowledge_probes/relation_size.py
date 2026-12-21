"""How large a checkpoint's relations are beside what they act on, on real records.

    python scripts/effect_knowledge_probes/relation_size.py CHECKPOINT [CHECKPOINT ...]
        --output DIR [--records N]

A relation is a typed link from one slot of a record to another. Each trunk
layer holds a key and a value vector per relation type: where slot i attends to
a slot j it is linked to, the key vector adds a bonus to the attention score of
the pair, and the value vector adds to what i reads from j. A vector's length
alone says little, since what it adds to depends on the slots. This measures,
per layer, over every linked pair of ``--records`` validation records:

- ``bonus``: the median of |the relation's bonus to the pair's attention score|;
- ``ordinary score``: the median of |the pair's attention score without it|;
- ``row spread``: the median spread (standard deviation) of slot i's attention
  scores over its row, the scale a bonus must reach to move the weights;
- ``bonus / spread, 90th percentile``;
- ``value share``: the median of the relation value vector's length against
  slot j's value vector's;
- ``weight on linked pairs`` and ``weight on linked pairs, relations off``: the
  mean attention weight from i to j with the relations as trained and zeroed;
- ``rows above 0.9`` and ``rows above 0.9, relations off``: the share of
  attention rows whose largest weight exceeds 0.9 (saturation).

Each value is the mean over the batches of 32 records, per layer and head-pooled.
Writes ``relation_size.csv`` (checkpoint, epoch, layer, measure, value) and
prints the same per checkpoint.

Nothing here does work at import time.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Records per forward pass.
BATCH = 32


def measure(layer, x, padding, relations) -> dict[str, float]:
    """One layer's measures over one batch: ``x`` the layer's input slots,
    ``relations`` its ``(batch, slot i, slot j, type)`` link rows."""
    import torch
    import torch.nn.functional as F

    batch, slots, _width = x.shape
    heads, d = layer.nhead, layer.head_width
    x = layer.norm1(x)
    q, k, v = F.linear(x, layer.self_attn.in_proj_weight,
                       layer.self_attn.in_proj_bias).chunk(3, -1)
    q, k, v = (t.view(batch, slots, heads, d).transpose(1, 2) for t in (q, k, v))
    scale = d ** -0.5
    scores = (q @ k.transpose(-1, -2)) * scale
    b, i, j, r = relations.unbind(1)
    bonus = torch.einsum("bhsd,htd->bhst", q, layer.rel_k)[b, :, i, r] * scale
    ordinary = scores[b, :, i, j]
    masked = (scores.masked_fill(padding[:, None, None, :], float("-inf"))
              if padding is not None else scores)
    keep = ~torch.isinf(masked)
    count = keep.sum(-1).clamp(min=1)
    mean = torch.where(keep, masked, 0).sum(-1) / count
    spread = ((torch.where(keep, masked - mean[..., None], 0) ** 2).sum(-1) / count).sqrt()
    row_spread = spread[b, :, i]
    bias = torch.zeros(batch, slots, slots, heads, device=x.device).index_put(
        (b, i, j), bonus, accumulate=True)
    on = torch.softmax(masked + bias.permute(0, 3, 1, 2), -1)
    off = torch.softmax(masked, -1)
    valid = (~padding if padding is not None
             else torch.ones(batch, slots, dtype=torch.bool, device=x.device))
    rows = valid[:, None, :].expand(batch, heads, slots)
    return {
        "bonus": bonus.abs().median().item(),
        "ordinary score": ordinary.abs().median().item(),
        "row spread": row_spread.median().item(),
        "bonus / spread, 90th percentile": (bonus.abs() / row_spread).quantile(0.9).item(),
        "value share": (layer.rel_v.norm(dim=-1)[:, r].T / v.norm(dim=-1)[b, :, j]).median().item(),
        "weight on linked pairs": on[b, :, i, j].mean().item(),
        "weight on linked pairs, relations off": off[b, :, i, j].mean().item(),
        "rows above 0.9": (on.max(-1).values[rows] > 0.9).float().mean().item(),
        "rows above 0.9, relations off": (off.max(-1).values[rows] > 0.9).float().mean().item(),
    }


def checkpoint_rows(path: Path, records: int) -> list[dict]:
    """Every layer's measures for one checkpoint, averaged over its batches."""
    import numpy as np
    import torch

    from effect_knowledge_probes import common
    from effect_knowledge_probes.probe_stages import validation_samples
    from effects.domain.relation_attention import RelationEncoderLayer

    context = common.probe_context(path)
    samples = validation_samples(context, records)
    model = context.model(samples)
    captured = []
    layers = [layer for layer in model.predictor.modules()
              if isinstance(layer, RelationEncoderLayer)]
    hooks = [layer.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append((module, args, kwargs)), with_kwargs=True)
        for layer in layers]
    values: dict[tuple[int, str], list[float]] = {}
    try:
        with torch.no_grad():
            for start in range(0, len(samples), BATCH):
                captured.clear()
                batch, _surfaces, _encoded = model.batcher.build(
                    samples[start:start + BATCH], model.encoder)
                model.predictor(batch)
                for number, (layer, args, kwargs) in enumerate(captured):
                    x = args[0] if args else kwargs["src"]
                    padding = kwargs.get("src_key_padding_mask",
                                         args[1] if len(args) > 1 else None)
                    relations = kwargs.get("relations", args[2] if len(args) > 2 else None)
                    for name, value in measure(layer, x.float(), padding, relations).items():
                        values.setdefault((number, name), []).append(value)
    finally:
        for hook in hooks:
            hook.remove()
    epoch = context.checkpoint.epoch
    return [{"checkpoint": path.as_posix(), "epoch": epoch, "layer": number,
             "measure": name, "value": round(float(np.mean(found)), 6)}
            for (number, name), found in values.items()]


def _print_layer(own: list[dict], layer: int, names: list[str]) -> None:
    """One table row: ``layer``'s value of each measure."""
    cells = {row["measure"]: row["value"] for row in own if row["layer"] == layer}
    print(f"| {layer} | " + " | ".join(f"{cells[name]:.3f}" for name in names) + " |")


def _print_checkpoint(rows: list[dict], checkpoint: str) -> None:
    """``checkpoint``'s table: a row per layer, a column per measure."""
    own = [row for row in rows if row["checkpoint"] == checkpoint]
    names = list(dict.fromkeys(row["measure"] for row in own))
    print(f"\n{checkpoint}  epoch {own[0]['epoch']}")
    print("| layer | " + " | ".join(names) + " |")
    print("|---:|" + "---:|" * len(names))
    for layer in sorted({row["layer"] for row in own}):
        _print_layer(own, layer, names)


def report(rows: list[dict]) -> None:
    """One table per checkpoint: a row per layer, a column per measure."""
    for checkpoint in dict.fromkeys(row["checkpoint"] for row in rows):
        _print_checkpoint(rows, checkpoint)


def run(args) -> int:
    rows = [row for path in args.checkpoints for row in checkpoint_rows(path, args.records)]
    with open(args.output / "relation_size.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report(rows)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True,
                        help="the report directory: relation_size.csv and run.json")
    parser.add_argument("--records", type=int, default=256,
                        help="validation records measured per checkpoint")
    return parser


def main() -> None:
    from price_predictor.infrastructure.run_manifest import ScriptRun, run_script

    args = _parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raise SystemExit(run_script(args.output, lambda: run(args), ScriptRun(
        script=__file__, inputs=list(args.checkpoints))))


if __name__ == "__main__":
    main()
