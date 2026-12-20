# Gen-3 effect model: data

The data behind [`../2026-10-30-effect-model-gen3-design.md`](../2026-10-30-effect-model-gen3-design.md), the gen-3 record, [`run-1.md`](run-1.md), its first training run's result, and [`run-2.md`](run-2.md), its second's.

To regenerate, from the repository root:

```
python scripts/effect_gen3_report/build_data.py output/effects/gen3/scratch/2026-12-06-pilot
python scripts/effect_gen3_report/build_heads_data.py
python scripts/effect_gen3_report/build_run_data.py models/effects/gen3/effect-model/2026-12-09-rule-mask-hard --checkpoint models/effects/gen3/effect-model/2026-12-09-rule-mask-hard/epochs/epoch-96.pt
python scripts/effect_gen3_report/build_run_data.py models/effects/gen3/effect-model/2026-12-16-lr-scale-1 --log-only
python scripts/effect_gen3_report/build_run_data.py models/effects/gen3/effect-model/2026-12-18-lr-scale-2 --log-only
python scripts/effect_gen3_report/build_validation_terms.py models/effects/gen3/effect-model/2026-12-09-rule-mask-hard
python scripts/effect_gen3_report/build_deviance_items.py models/effects/gen3/effect-model/2026-12-09-rule-mask-hard --probe-set-dir output/effects/gen3/reports/2026-12-08-selection-set
python scripts/effect_gen3_report/make_charts.py
```

`build_data.py` takes each pilot's run directory; a pilot already in the CSV and not named keeps its row, so a pilot whose run directory has been deleted keeps its figures. `build_heads_data.py` reads `rules/heads/` and `rules/gen3-fields.json`. With `--findings`, the heads workflow's output JSON, it also rewrites `heads-findings.csv`; without it that file is kept, since the workflow's output is kept nowhere else. `build_run_data.py` takes one training run's directory and the checkpoint it reports, reads that run's console log, checkpoints, ability cache (`output/effects/gen3/cache/<run>/<epoch dir>/`) and reports (`output/effects/gen3/reports/<run>/<epoch dir>/`), and replaces that run's rows in each file below, keeping other runs' rows by their `run` column; `sources.json` names each run's checkpoint. With `--log-only` it reads only the console log and writes only `training-epochs.csv` and `training-fields.csv`, for a run with no reports yet. `build_validation_terms.py` and `build_deviance_items.py` rescore every checkpoint a training run kept (with `PYTHONPATH` holding `src` and `scripts`), on the corpus's two validation samples and on the selection set's selection half; each takes about 20 minutes on the GPU. `make_charts.py` draws `charts/` from these files and gen-2's `embedding_probes.csv`.

## Data

The data files call the affected output `gate`, the name run 1 logged it under. The affected
output is the per-entity head's probability that the ability changed an entity, P(affected). Its
rows are the `gate` rows of `training-fields.csv`, `validation-terms.csv`, `deviance-items.csv`,
`relation-ablation.csv` and `reporting-items.csv`, and its F1 is the `gate_f1` column of
`training-epochs.csv`.

| file | one row per | source |
|---|---|---|
| `pilots.csv` | collection pilot: workers, records and how many are gen-3, games and games with a game-end marker, hours from first to last record, games per hour, gzipped shard KB and JSON MB per game, records and decision records per game, directed-fork records and those missing `fork`, `aimed_at` or `directed`, records outside directed forks carrying `directed`, and the two SC-004 counts (a trigger's effect half holding the death that fired it; one death filed in two effect halves, one a trigger's, with no return to the battlefield between) | the pilot's shards and `run.json` |
| `heads-verdicts.csv` | output verdict and input completeness of the rules map's rerun against the gen-3 model, with the rules learnable by gen-2's model (the earlier map) and by gen-3's | `rules/heads/` |
| `heads-gaps.csv` | name a heads line gives for what keeps its rule from being learnable: input or output, the reason (the registry's dropped reason, or the gen-3 field it maps to, built narrower than the rule needs), and the rules that name it | `rules/heads/`, `rules/gen3-fields.json` |
| `heads-findings.csv` | finding of the rerun's second reading (a line it changed, a line it could not decide, a wider problem) with the settlement that decided it: kept, changed, or open outside the map | the heads workflow's result, transcribed |
| `training-epochs.csv` | training run and epoch: training and both strata's validation losses, the affected output's F1 (`gate_f1`), zone accuracy, mean explained deviance, the sum of the per-entity fields' terms in the card-disjoint loss, explained deviance by head (per-entity, verdict, created objects) on each stratum, each stratum's four control components and score, the control score and the best so far | the run's `console.log` |
| `training-fields.csv` | training run, epoch and output field: the field's card-disjoint loss and the percentage of its constant-prediction loss the model removes | the run's `console.log` |
| `checkpoint-tables.csv` | training run and kept checkpoint: the median token row's change since the first kept checkpoint (as a share of its length), the tokens that never changed, and the total size of the relation key and value tables | the run's checkpoints |
| `relation-types.csv` | training run and relation type (forward or reverse): the length of its key and value vectors against a slot's key and value, averaged over layers and heads | the reported checkpoint |
| `e-variance.csv` | training run and principal component of `e` over the distinct texts of real cards and tokens: its share of the variance | the reported checkpoint's ability cache |
| `reporting-items.csv` | training run, stratum, control component and item on the reporting half: the item's score, with each stratum's four components and score as `summary` rows | the evaluation's `console.log` |
| `gate2.csv` | training run and keyword: gate 2's verdict, records, share of records moving the way the rules say, whether under-sampled, and the keyword's share of the move | the evaluation's `console.log` |
| `embedding-probes.csv` | training run and script target: the linear probe's metric and out-of-fold score from the full `e` | the embedding probes' `probes_script.csv` |
| `surface-agreement.csv` | training run and group of real lines (all, by altered copy, by line kind): pairs, the mean cosine of a line's prose `e` with its own, a random and a same-API line's script `e`, the share nearer its own than the same-API line's, and its own script reading's median rank and share ranked first and in the top 10 | the surface-agreement probe's per-pair CSV |
| `surface-agreement-api.csv` | training run and API type with at least 300 pairs: pairs, the mean cosine with its own script reading, and its median rank | the surface-agreement probe's per-pair CSV |
| `validation-terms.csv` | training run, kept checkpoint, validation stratum and loss term (a per-entity field, or a record head's term as `<head>.<term>`): its loss and the best constant's loss on the validation sample, in nats per record, the denominator the run divides it by, and its share of the logged validation loss (loss over denominator); the terms a sample never varies are summed into one `<head>.unvaried` row per head, and a `total` row holds the logged validation loss, which the shares sum to | the run's checkpoints, rescored |
| `deviance-items.csv` | training run, kept checkpoint, stratum and control-score deviance item on the selection half: its explained deviance, clipped at −1 as the control score clips it | the run's checkpoints, rescored |
| `relation-ablation.csv` | training run, relation variant (as trained, every relation removed, or one family removed), reporting-half stratum, control component and item: the item's score, with each stratum's four components and score as `summary` rows | the relation ablation's `relation_ablation.csv` |
| `anthem.csv` | training run, scenario (`destroyed`: the anthem removed from a board where it keeps a damaged creature alive; `leaves`: the anthem leaving in the record itself), relation variant (as trained, every relation removed, `affects` removed, `attached to` removed) and measure: the measure's value, with each scenario's record and creature counts under the variant `all` | the anthem probe's `console.log`, its last run |
| `relation-size.csv` | training run, probed epoch, trunk layer and measure: how large the relations are beside the slots on 256 validation records (value share, bonus to a linked pair's attention score, the row's score spread, attention weight on linked pairs and saturated rows, with and without the relations) | the relation-size probe's `relation_size.csv`, every epoch directory of the reports run |
| `gen3-probes.csv` | training run, stratum half and gen-3 knowledge probe (conditions, anthem, target legality): records and AUC | the knowledge probes' `halves.md` |
