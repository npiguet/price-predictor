# Gen-3 effect model: data

The data behind [`../2026-10-30-effect-model-gen3-design.md`](../2026-10-30-effect-model-gen3-design.md), the gen-3 record.

To regenerate, from the repository root, naming each pilot's run directory:

```
python scripts/effect_gen3_report/build_data.py output/effects/gen3/scratch/2026-12-06-pilot
```

A pilot already in the CSV and not named keeps its row, so a pilot whose run directory has been deleted keeps its figures.

## Data

| file | one row per | source |
|---|---|---|
| `pilots.csv` | collection pilot: workers, records and how many are gen-3, games and games with a game-end marker, hours from first to last record, games per hour, gzipped shard KB and JSON MB per game, records and decision records per game, directed-fork records and those missing `fork`, `aimed_at` or `directed`, records outside directed forks carrying `directed`, and the two SC-004 counts (a trigger's effect half holding the death that fired it; one death filed in two effect halves, one a trigger's, with no return to the battlefield between) | the pilot's shards and `run.json` |
