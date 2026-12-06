# Gen-3 effect model: data

The data behind [`../2026-10-30-effect-model-gen3-design.md`](../2026-10-30-effect-model-gen3-design.md), the gen-3 record.

To regenerate, from the repository root:

```
python scripts/effect_gen3_report/build_data.py output/effects/gen3/scratch/2026-12-06-pilot
python scripts/effect_gen3_report/build_heads_data.py
```

`build_data.py` takes each pilot's run directory; a pilot already in the CSV and not named keeps its row, so a pilot whose run directory has been deleted keeps its figures. `build_heads_data.py` reads `rules/heads/` and `rules/gen3-fields.json`. With `--findings`, the heads workflow's output JSON, it also rewrites `heads-findings.csv`; without it that file is kept, since the workflow's output is kept nowhere else.

## Data

| file | one row per | source |
|---|---|---|
| `pilots.csv` | collection pilot: workers, records and how many are gen-3, games and games with a game-end marker, hours from first to last record, games per hour, gzipped shard KB and JSON MB per game, records and decision records per game, directed-fork records and those missing `fork`, `aimed_at` or `directed`, records outside directed forks carrying `directed`, and the two SC-004 counts (a trigger's effect half holding the death that fired it; one death filed in two effect halves, one a trigger's, with no return to the battlefield between) | the pilot's shards and `run.json` |
| `heads-verdicts.csv` | output verdict and input completeness of the rules map's rerun against the gen-3 model, with the rules learnable by gen-2's model (the earlier map) and by gen-3's | `rules/heads/` |
| `heads-gaps.csv` | name a heads line gives for what keeps its rule from being learnable: input or output, the reason (the registry's dropped reason, or the gen-3 field it maps to, built narrower than the rule needs), and the rules that name it | `rules/heads/`, `rules/gen3-fields.json` |
| `heads-findings.csv` | finding of the rerun's second reading (a line it changed, a line it could not decide, a wider problem) with the settlement that decided it: kept, changed, or open outside the map | the heads workflow's result, transcribed |
