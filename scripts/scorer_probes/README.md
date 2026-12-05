# Scorer-behavior probes

The probe battery behind
[`experiments/2026-08-27-scorer-preferences.md`](../../experiments/2026-08-27-scorer-preferences.md)
— inference-only analyses of the gen-4 production sealed scorer. Every script
loads the scorer checkpoint via `probe_lib.py`, scores decks in batched forward
passes, and writes its outputs to `--out-dir`, the run directory, with a
`run.json` there (the **artifact-layout** skill). One battery is one run: every
script gets the same `--out-dir`, and a script that reads an earlier script's
output names that file by a flag of its own (`--t0-decks`, `--card-values`,
`--text-pca`, `--forge-hints`, `--t1-deltas`, `--labels`, `--probes-dir`).

Run from the repo root with the repo venv:
`.venv\Scripts\python.exe -u scripts\scorer_probes\<script> <flags>`. Every
input path is a required flag; `--help` lists a script's. Most scripts accept
`--smoke` (tiny CPU run).

## Inputs

The record's run read these (`NAS` is `Y:\Nicolas\mtg\mtg-models-data`):

| flag | input | the record's file |
|---|---|---|
| `--scorer-checkpoint` | the production scorer | `NAS\models\sealed\gen4\scorer\2026-05-18-enc512-ff2176-mwlog\512-best_l6_h4_s4_ff2176_mlp512_lr1e-05_mwlog.pt` |
| `--cards-path` | converted cards with their 512-dimension embeddings beside them (`python -m price_predictor convert`, then `python -m sealed encode-cards` with the gen-4 encoder) | not kept; rebuild |
| `--winnability-labels` | winnability labels | `NAS\output\sealed\gen3\reports\2026-05-17-card-win-rates\winnability-labels.txt` |
| `--match-files` (t0, t2, t4) | the Bo7 match files, oldest first | `match-outcomes-gen0.txt.gz`, `-gen1-vs-0.txt.gz`, `-gen2-vs-0-1.txt.gz`, `-gen3-vs-0-2.txt`, `-gen3-vs-forge-best.txt`, `-gen4-vs-forge-best-gen3.txt`, `-gen5-vs-gen4-forge.txt`, under `NAS\output\sealed\gen{1..5}\records\` |
| `--match-file` (t5, t5c, t6, t7) | the gen-5 match file | `NAS\output\sealed\gen5\records\2026-05-26-vs-gen4-forge\match-outcomes-gen5-vs-gen4-forge.txt` |
| `--groups-match-file` (t5 `--groups`) | the other post-cutoff match file | `NAS\output\sealed\gen4\records\2026-05-21-vs-forge-best-gen3\match-outcomes-gen4-vs-forge-best-gen3.txt` |
| `--pools`, `--decks` (t1, t3, t7: 256; t8: 512) | pools and the decks built from them | `NAS\output\sealed\gen4\corpus\2026-05-18-pools-enc{256,512}\`, `…\2026-05-19-decks-enc{256,512}\` |
| `--unweighted-small-checkpoint`, `--unweighted-big-checkpoint` (t7) | the sibling scorers | `NAS\models\sealed\gen4\scorer\2026-05-17-enc512-ff1088\`, `…\2026-05-17-enc512-ff2176\` |
| `--decks-gen4-512`, `--decks-gen4-256`, `--decks-gen5`, `--gen0-match-file` (post_hoc_slices) | deck files and the gen-0 match file | as above; `NAS\output\sealed\gen5\corpus\2026-05-26-decks\generated-decks-gen5.txt` |
| `--all-printings`, `--all-prices` (t2, rarity_probe) | MTGJSON dumps | `resources\` |
| `--forge-res` (forge_hints, human_rank_probe) | Forge's `forge-gui/res` | `..\forge\forge-gui\res` |
| `--images-dir` (make_figures) | where the figures go | `experiments\images\` |

## Script → document section

| script | document section(s) it feeds | output |
|---|---|---|
| `probe_lib.py` | shared harness (checkpoint load, batched scoring, corpus readers, card features, winnability labels) | — |
| `card_store.py` | the converted cards, their embeddings and the basic-land test without torch, for the scripts that never score a deck (`label_probe`, `make_text_pca`, `make_figures`, the card sections of `post_hoc_slices`) | — |
| `t0_landscape.py` | "Three quarters of the score range…"; builder means; inputs to T7-A | `t0_decks.csv` |
| `t5_ablation.py` | "The card-text embedding carries the signal…" (ablation table, bag-of-text); with `--groups`, the per-group ablation of the 32 deterministic features (paired stats, both post-cutoff corpora) — "Inside the deterministic features…" | `t5_ablation.json`; `t5_groups.json` |
| `t5c_label_weights.py` | how heavily the scorer weights each label axis: regression on the T2 card values + text-direction perturbation — "The scorer pulls hardest…" (needs t2's CSV and the PCA) | `t5c_results.json` |
| `make_text_pca.py` | PC1/top-k variance shares; label regression naming the leading axes (PC1 = played-rate, PC2 = winnability); input for t6 P1 | `text_pca_512.npz`, `text_pc_labels.json` |
| `t6_mechanism.py` | "The pooling layer is a plain average…", "Two numbers per card…", OOD envelope | `t6_results.json`; the report on stdout (the record's run kept it as `t6_report.md`) |
| `t6_mechanism_parts/` | t6's modules: the scorer kit, deck sample and fidelity row (`common`), one per probe (P1 `truncation`, P2 `smoothing`, P3 `magnitude`, P4 `replication`, P5 `ood`) | — |
| `t1_meansum.py` | add-a-card penalty; land-class deltas ("…wants 22 nonland cards and 18 lands") | `t1_add_deltas.csv`; the report on stdout (kept as `t1_report.md`) |
| `t3_ladders.py` | all of "Deck-shape preferences" except nonland card counts (color, creature, curve, spread, splash, fixing ladders) | `t3_ladders.csv`; the report on stdout (kept as `t3_report.md`) |
| `t2_marginal_values.py` + `t2_analyze.py` | all of "Card preferences" (v_swap, category/MV/flying/rarity tables, regressions) | `t2_card_values.csv`; `t2_analyze.py`'s report on stdout (kept as `t2_report.md`) |
| `t4_synergy.py` | all of "Synergy and interactions" (dose-response ΔΔ, duplicates, removal ladder) | `t4_results.json`; the report on stdout (kept as `t4_report.md`) |
| `t4_synergy_parts/` | t4's modules: context decks, curated entries, one per probe (P-A, P-B, P-C), the report | — |
| `t7_artifacts.py` | "The ruler" calibration; builder fingerprint; 22/23/24-nonland-card preference; sibling-checkpoint agreement; draft-rank and blacklist joins | `t7_results.json`; the report on stdout (kept as `t7_report.md`) |
| `t7_artifacts_parts/` | t7's modules: the aligned pairs, scoring kit and quantile bins (`common`), one per probe (A `fingerprint`, B `land_count`, C `calibration`, D1 `siblings`, D2 `forge_joins`) | — |
| `t8_noncreature_mix.py` | "Half of every noncreature slot goes to removal…" and "Removal takes the plurality in every color but blue and green" — archetype take rates and quality-matched lift over the 10,000 aligned pool/deck pairs, overall, by removal subtype, by color, and by within-pool label rank (the depth check reconciling this with t4's flat removal-share ladder). `--audit N` lists the most-available cards still landing in the residual class | `t8_noncreature_mix.csv`, `t8_report.md` |
| `forge_hints.py` | Forge `AI:RemoveDeck` + human draft-rank extraction (input to t7-D2) | `forge_hints.csv` |
| `forge_rankings.py` | Forge's draft-ranking readers that `forge_hints.py` and `human_rank_probe.py` share | — |
| `post_hoc_slices.py` | prose numbers with no t-script: within-set correlations, set offsets, dynamic range, nonbasic-land counts, gen4-512 color distribution, card-class slices (tricks/counterspells/planeswalkers/vehicles/X/hybrid), text-length null, on/off-color add decomposition, multi-face slice, splash economics + 5-color census, forge-best add robustness | stdout; `post_hoc_colors.json` (section `colors`) |
| `post_hoc_slices_parts/` | post_hoc's sections, one module each (`t0`, `decks`, `t2class`, `t1color`, `colors`, `addrobust`) | — |
| `make_figures.py` | renders the document's figures (calibration, ablation, PC-truncation, PC-label meanings, label weights, det groups, builder scores, shape ladders, color economics, land adds, card values, synergy dose, noncreature mix, noncreature colors) from `--probes-dir` | `2026-08-27-scorer-*.png/.svg` in `--images-dir` |
| `label_probe.py` → `rarity_probe.py` / `human_rank_probe.py` | label-level numbers ("0.57 sd above human pick order", power-vs-toughness, rarity gradient) — run in that order (`labels_joined.csv` feeds the other two) | `labels_joined.csv`, stdout |
| `synergy_pairs.json` | the curated 60-triple synergy dataset used by t4 | — |

## Order for a from-scratch rerun

1. `t0_landscape.py` (t7-A reads its CSV)
2. `make_text_pca.py` (t6 P1 reads the npz)
3. `forge_hints.py` (t7-D2 reads its CSV)
4. `t1_meansum.py`, `t2_marginal_values.py` → `t2_analyze.py`, `t3_ladders.py`,
   `t4_synergy.py`, `t5_ablation.py`, `t5_ablation.py --groups`, `t6_mechanism.py`, `t7_artifacts.py`,
   `t8_noncreature_mix.py` — any order
5. `t5c_label_weights.py` (reads t2's CSV and the PCA), `post_hoc_slices.py`
   (reads t0's, t1's and t2's CSVs), then `make_figures.py`; label-level: `label_probe.py` → `rarity_probe.py`,
   `human_rank_probe.py`

Scores are checkpoint-specific: rerunning against a different scorer checkpoint
(`--scorer-checkpoint`, with `--cards-path` encoded by that scorer's encoder) is
the intended way to repeat the study on a future generation.
