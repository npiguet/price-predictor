"""How far a prose checkpoint puts a real line read as prose from the same line read as script.

    python scripts/effect_embedding_probes/surface_agreement.py --checkpoint PATH
        --abilities-root DIR --altered-card-scripts DIR (--output DIR | --reports-dir DIR)

A prose checkpoint reads a real card's line as its prose and an altered card's
line as its script reading (the script with its free-text parameters dropped).
This encodes every real line with a script both ways with the checkpoint's
encoder and asks whether the two readings of one line land together:

- the cosine between the two ``e`` of each line, centred on the mean prose ``e``;
- the same between a line's prose ``e`` and the script ``e`` of a random other
  line, and of a random other line of the same API type;
- where the line's own script ``e`` ranks among every line's script ``e`` by
  nearness to its prose ``e`` (rank 1: nearest).

Lines are split by whether their card has an altered copy, whose script
reading the checkpoint trained on, and by line kind. A script checkpoint reads
every real line as its script, so the comparison is for prose checkpoints.

Writes ``surface_agreement.md`` and ``surface_agreement.csv`` (one row per
distinct pair of readings) into the report directory.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effect_embedding_probes.common import (  # noqa: E402
    add_probe_arguments,
    resolve_paths,
    write_markdown,
)

SEED = 0
#: An altered card's sidecar names it ``<card> altered <8 hex digits>``.
_ALTERED = re.compile(r"^(.*) altered [0-9a-f]{8}$")


def altered_sources(altered_root: Path) -> set[str]:
    """The names of the real cards the altered-card tree holds a copy of."""
    from effects.infrastructure.sidecar_io import iter_sidecars

    return {match[1] for _path, sidecar in iter_sidecars(altered_root)
            if (match := _ALTERED.match(sidecar.card))}


def _sidecar_pairs(runner, sidecar_path: Path, sidecar, sources: set[str]):
    """``(key, row)`` for each line of ``sidecar`` with both a prose and a
    script reading: the key is the pair of readings."""
    from effects.infrastructure.sidecar_io import rendered_prose

    rendered = rendered_prose(sidecar_path, sidecar)
    for line in sidecar.lines:
        prose = line.prose_in(rendered)
        if not prose or not line.script_text:
            continue
        prose_unit, script_unit = runner.unit_of(line, prose), runner.unit_of(line, None)
        yield (prose_unit, script_unit), {
            "prose_unit": prose_unit, "script_unit": script_unit,
            "card": sidecar.card, "api": line.script_api_type or "(none)",
            "line_kind": line.line_kind, "altered_copy": sidecar.card in sources,
        }


def reading_pairs(runner, cards_folders, sources: set[str]) -> pd.DataFrame:
    """One row per distinct (prose, script reading) pair of a real line."""
    from effects.infrastructure.sidecar_io import iter_sidecars

    rows: dict[tuple, dict] = {}
    for folder in cards_folders:
        for sidecar_path, sidecar in iter_sidecars(folder):
            for key, row in _sidecar_pairs(runner, sidecar_path, sidecar, sources):
                rows.setdefault(key, row)
    return pd.DataFrame(list(rows.values()))


def _centred_unit(matrix: np.ndarray, centre: np.ndarray) -> np.ndarray:
    shifted = matrix - centre
    return shifted / np.linalg.norm(shifted, axis=1, keepdims=True)


def same_api_partner(apis: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each row, another row of the same API type (itself when it is alone)."""
    partner = np.arange(len(apis))
    for api in np.unique(apis):
        rows = np.flatnonzero(apis == api)
        if len(rows) > 1:
            shuffled = rows.copy()
            while np.any(shuffled == rows):
                rng.shuffle(shuffled)
            partner[rows] = shuffled
    return partner


def measure(pairs: pd.DataFrame, prose_e: np.ndarray, script_e: np.ndarray) -> pd.DataFrame:
    """Each pair's cosines and its own script reading's rank."""
    rng = np.random.default_rng(SEED)
    centre = prose_e.mean(0)
    prose, script = _centred_unit(prose_e, centre), _centred_unit(script_e, centre)
    pairs = pairs.drop(columns=["prose_unit", "script_unit"]).copy()
    pairs["cosine_own"] = np.einsum("ij,ij->i", prose, script)
    other = rng.permutation(len(pairs))
    pairs["cosine_random"] = np.einsum("ij,ij->i", prose, script[other])
    same = same_api_partner(pairs.api.to_numpy(), rng)
    pairs["cosine_same_api"] = np.where(
        same != np.arange(len(pairs)), np.einsum("ij,ij->i", prose, script[same]), np.nan)
    ranks = np.empty(len(pairs), dtype=np.int64)
    for start in range(0, len(pairs), 2048):
        block = prose[start:start + 2048] @ script.T
        own = block[np.arange(len(block)), np.arange(start, start + len(block))]
        ranks[start:start + len(block)] = (block > own[:, None]).sum(1) + 1
    pairs["own_rank"] = ranks
    return pairs


def summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """The measures overall, by altered copy and by line kind."""
    groups = [("all lines", pairs),
              ("card has an altered copy", pairs[pairs.altered_copy]),
              ("card has none", pairs[~pairs.altered_copy])]
    groups += [(f"line kind: {kind}", rows) for kind, rows in pairs.groupby("line_kind")
               if len(rows) >= 100]
    return pd.DataFrame([{
        "lines": name, "pairs": len(rows),
        "cosine own": rows.cosine_own.mean(),
        "cosine random": rows.cosine_random.mean(),
        "cosine same API": rows.cosine_same_api.mean(),
        "own nearer than same API": (rows.cosine_own > rows.cosine_same_api)[
            rows.cosine_same_api.notna()].mean(),
        "own rank median": rows.own_rank.median(),
        "own rank 1": (rows.own_rank == 1).mean(),
        "own rank in top 10": (rows.own_rank <= 10).mean(),
    } for name, rows in groups])


def main() -> None:
    parser = add_probe_arguments(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    parser.add_argument("--altered-card-scripts", type=Path, required=True,
                        help="The altered-card tree the checkpoint's corpus was built with")
    args = parser.parse_args()
    paths = resolve_paths(args)
    from effects.application.encode_abilities import build_runner
    from effects.infrastructure.effect_model_store import (
        inference_files,
        load_effect_checkpoint,
    )

    checkpoint = load_effect_checkpoint(Path(args.checkpoint))
    runner = build_runner(checkpoint, inference_files(checkpoint))
    pairs = reading_pairs(runner, paths.cards_folders, altered_sources(args.altered_card_scripts))
    print(f"{len(pairs)} distinct pairs of readings; encoding both sides", flush=True)
    prose_e = runner.encode(list(pairs.prose_unit))
    script_e = runner.encode(list(pairs.script_unit))
    measured = measure(pairs, prose_e, script_e)
    measured.to_csv(paths.out / "surface_agreement.csv", index=False)
    table = summary(measured)
    write_markdown(table, paths.out / "surface_agreement.md",
                   "Prose against script reading of the same real line")
    print(table.to_string(index=False))


if __name__ == "__main__":
    from effect_embedding_probes.common import main_with_manifest

    main_with_manifest(main, __file__)
