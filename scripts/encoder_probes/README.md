# Encoder-behavior probes

The probe battery behind
[`experiments/2026-08-28-encoder-preferences.md`](../../experiments/2026-08-28-encoder-preferences.md)
— label-side and inference-only analyses of the gen-4 production sealed card
encoder. Scripts load the encoder checkpoint and cached embeddings via
`probe_lib.py` and write their outputs to `--out-dir`, the run directory, with a
`run.json` there (the **artifact-layout** skill). One battery is one run: every
script gets the same `--out-dir`. The intermediates `p0_build.py` and
`p0b_card_table.py` leave there (`join_table.pkl`, `unjoined.csv`,
`printings.pkl`, `corpus_embeddings.npz`, `subtype_freq.pkl`, `probes_*.pkl`,
`card_table.pkl`) are what every later probe reads from its own `--out-dir`;
a script that reads another script's output file names that file by a flag of
its own (`--card-table`, `--mediation-table`, `--c1-scale`, `--c1-pairwise-raw`,
`--s-r17-neighbours`, `--r1a-r2-agg`, `--r1a-pred-shift`, `--r1c-variants`,
`--probes-dir`).

Run from the repo root with the repo venv:
`.venv\Scripts\python.exe -u scripts\encoder_probes\<script> <flags>`. Every
input path is a required flag; `--help` lists a script's. Every probe that
reads the card frame takes the join table's inputs (`--cards-path`,
`--winnability-labels`, `--forge-hints`, `--all-printings`): they are read only when
`join_table.pkl` is not yet in `--out-dir`. The probes that re-encode text add
`--encoder-checkpoint` and `--vocab-path`; `r2a_memorization.py` and
`s_r17b.py` take `--vocab-path` alone.

## Inputs

The record's run read these (`NAS` is `Y:\Nicolas\mtg\mtg-models-data`):

| flag | input | the record's file |
|---|---|---|
| `--encoder-checkpoint` | the gen-4 512-dimension sealed encoder | `NAS\models\sealed\gen4\encoder\2026-05-17-attn-6l8h8q-512d\full-20260517-014759-attn-6l-8h-8q-0.1mlm-512d.pt` |
| `--vocab-path` | the vocabulary it tokenizes with | `NAS\output\sealed\gen4\inputs\2026-05-11-vocabulary\vocab.txt` |
| `--cards-path` | converted cards with their 512-dimension embeddings beside them (`python -m price_predictor convert`, then `python -m sealed encode-cards --encoder-checkpoint` with the encoder above, without `--card-embeddings-path`) | not kept; rebuild |
| `--winnability-labels` | winnability labels | `NAS\output\sealed\gen3\reports\2026-05-17-card-win-rates\winnability-labels.txt` |
| `--forge-hints` | Forge's AI blacklist flags and human draft ranks (`scripts/scorer_probes/forge_hints.py`); a missing file leaves the Forge columns out of the join table, but `l_analyze.py` needs it | not kept; rebuild |
| `--all-printings` | MTGJSON dump, for earliest printings; a missing file leaves them out | `resources\AllPrintings.json` |
| `--training-log` (p0_build) | the encoder training run's console, for its `Card-level split:` line | `NAS\models\sealed\gen4\encoder\2026-05-17-attn-6l8h8q-512d\console.log` |
| `--corpus` (l_mediation) | the per-game cards-played corpus | `NAS\output\sealed\gen3\corpus\2026-05-11-bo1-cleaned\cards-played-bo1-embedding.cleaned.txt` |
| `--card-table` (l_mediation, l_analyze) | `card_table.pkl` | this battery's `p0b_card_table.py` |
| `--mediation-table` (l_analyze, c8) | `l_mediation_table.pkl` | this battery's `l_mediation.py` |
| `--c1-scale` (c8), `--c1-pairwise-raw` (c1b) | `c1_scale.csv`, `c1_pairwise_raw.npz` | this battery's `c1_keywords.py` |
| `--s-r17-neighbours` (s_r17b) | `s_r17_neighbours.npy` | this battery's `s_r17.py` |
| `--r1a-r2-agg`, `--r1a-pred-shift`, `--r1c-variants` (r1r2_derived) | `r1a_shuffle_r2_agg.csv`, `r1a_shuffle_pred_shift.csv`, `r1c_variants.csv` | this battery's `r1a_shuffle.py`, `r1c_scope_negation.py` |
| `--probes-dir` (make_figures) | the run directory the battery wrote | this battery's `--out-dir` |
| `--images-dir` (make_figures) | where the figures go | `experiments\images\` |

## Script → document section

| script(s) | document section it feeds | output |
|---|---|---|
| `probe_lib.py` | shared harness every probe imports: the card-table-merged frame every probe analyses, probe save/load and prediction, fidelity/honest ridge probes, read-off of edited texts in label-SD units and its paired contrasts, a card's placebo variants (`placebo_variants`, R1c and R2c), the per-head bootstrap CI, the label-side feature effect (`effect`, `FeatureDesign`, `with_predictions`), result writers; imports back every name of the `probe_*` modules below, so a probe reaches them all as `probe_lib.<name>` | — |
| `probe_paths.py` | the harness's input flags (`add_join_arguments`, `add_encoder_arguments`) and `EncoderPaths`, the paths one script reads and writes, with the intermediates it locates in `--out-dir` | — |
| `probe_join.py` | label↔text↔printings join: name → converted-file resolution, seed-42 split reconstruction, Forge hints, earliest printings, the cached join table | — |
| `probe_encoder.py` | checkpoint load + bit-exact re-encode (`EncoderRunner`), the converted-text reader | — |
| `probe_embeddings.py` | the cached `.npz` pooled card vectors: per-card matrix, corpus cloud, manifold gate | — |
| `probe_classes.py` | functional-reprint equivalence classes and their label variance decomposition | — |
| `probe_placebo.py` | placebo edits and the corpus subtype frequencies they draw on | — |
| `probe_pairwise_scale.py` | the one-dimensional additive scale fitted to pairwise swap differences, and its cluster bootstrap (C1, C5) | — |
| `probe_vocabulary.py` | the keyword vocabulary and `kw_*` flag names of the card table, which `p0b_card_table.py` writes and `c_common.py` reads | — |
| `c_common.py` | converted-card text surgery and the keyword/tribe vocabularies the C battery edits | — |
| `mediation_table.py` | the column layout of `l_mediation_table.pkl` (a `Stratum` names its four counters) and the per-stratum score, played rate and draw score read from it | — |
| `s_common.py` | CPU-only helpers of the `s_*` scripts: the `ProbeFrame` (frame, embeddings, both probe sets and their predictions), the AI-hostile classes and their matched deficit, neighbour search, the nameable feature table | — |
| `p0_build.py` | builds/caches everything the harness serves; validation tables | `p0_report.md`, `join_table.pkl`, `probes_*.pkl`, `equivalence_classes.json` |
| `p0b_card_table.py` | the per-card nameable-feature table (mana-cost breakdown, type/keyword/phrase flags, text-shape counts) joined to the labels; the feature source for `probe_lib.load_frame`, `l_analyze.py` and the nameable-feature comparison in `s_r18.py` | `card_table.pkl` |
| `l_analyze_parts/` | `l_analyze.py`'s sections, one module each (`verification`, `artifacts`, `channels`, `game_length`, `set_scores`, `noise_floor`, `cast_lift`, `blacklist`), with the joined frame (`frame`), the channel regressions (`effects`) and the report (`report`) | — |
| `l_mediation.py`, `l_analyze.py` | "The labels grade the builder…" — the w/m/d channel decomposition, forge-best mirror, game-length strata, set offsets, play/draw noise floor, cast_lift anatomy, blacklist channel | `l_mediation_table.pkl`, `l_report.md`, `l_channels.csv` |
| `r1a_shuffle.py`, `r1b_line_attribution.py`, `r1c_scope_negation.py` | "What transfers is mostly a bag of words…" — shuffle battery, line-attribution index, scope/negation flips | `r1a_*.csv`/`.json`, `r1b_*.csv`, `r1b_summary.json`, `r1c_variants.csv`, `r1c_summary.json` |
| `r2a_memorization.py`, `r2c_placebo_split.py` | "Half of the encoder's knowledge is memorized…" — half-probe design, equivalence-class bound, placebo brittleness | `r2a_decile_r2.csv`, `r2b_*.csv`, `r2ab_summary.json`, `r2c_*.csv`, `r2c_summary.json` |
| `r1r2_derived.py` | derived R1/R2 statistics: shuffle survival ratios, the null-adjusted flip effect | `r1a_validation_r2_table.csv`, `r1a_survival_table.csv`, `r1a_pred_shift_table.csv`, `r1c_null_adjusted.csv` |
| `s_r3.py`, `s_r4.py`, `s_r5.py` | "Nine labels supervise about three real axes" | `s_r3.json`, `s_r4.json`, `s_r5.json` |
| `s_r8.py` | played_rate as the agency axis; the five orthogonal collapse-class directions, their split-half reliability and the deficits' bootstrap SEs | `s_r8.json`, `s_r8b.json`, `s_r8c.json` |
| `s_r17*.py` | "The encoder disagrees with its labels in the response…" — residual table, blacklist over-prediction, neighborhood smoothing (`s_r17b.py` with the embedding neighbourhood, `s_r17b.py --neighbours bow` with a bag-of-tokens one) | `s_r17.json`, `s_r17b.json`, `s_r17c.json`, `s_r17_*.pkl`/`.npy` |
| `s_r18.py` | the nameability curve; encoder vs the nameable feature table on the encoder's own split | `s_r18.json`, `s_r18_curve.pkl`, `s_r18b.json` |
| `c1_keywords.py`, `c1b_interactions.py` | the keyword ladder, flying×size, deathtouch+trample | `c1_*.csv`/`.json`, `c1b_*.csv`/`.json` |
| `c8_kw_vanilla.py` | the label side of the keyword figure: keyword values vs keywordless creatures on one joint baseline (supersedes `c7_labelside.py`'s keyword family, whose keyword-count control benchmarked each keyword against the other keywords' flying-heavy mix), plus the per-keyword channel split | `c8_kw_vanilla.csv` |
| `c9_kw_pairs.py` | the 120-pair keyword interaction matrix (layout-matched 2×2s with a fear control, both slot orders, double-centered); overturns c1b's deathtouch+trample bonus | `c9_kw_pairs.csv` |
| `c10_cost_sweep.py` | the mana-cost section: generic-cost sweeps on both labels (card costs and activated-ability costs), the {T} contrasts, and the same-text-different-cost label families | `c10_*.csv` |
| `c11_pip_ladder.py` | the pip-intensity ladder: real single-pip {k}{M} cards (k 2–6, {M} = one fixed color) re-encoded at the four color intensities of their own MV, both labels, per card class | `c11_pip_ladder.csv` |
| `c12_on_curve.py` | the encoder's mana curve figure: vanilla statlines P 0–8 × T 1–8 swept over MV 1–10, best-read cost per statline | `c12_on_curve.csv`, `c12_best_mv.csv` |
| `c13_lifegain_split.py` | the gain-life label split into sole-clause and rider populations; the label-side reference for the ladder's lifegain floor | `c13_lifegain_split.csv` |
| `c2_statlines.py` | P−T gradient, N/N and cost sweeps, {X}, the color fee | `c2_*.csv`/`.json` |
| `c3_removal.py` | the spell-effect ladder and aura variants | `c3_*.csv`/`.json` |
| `c4_body_vs_spell.py` | body premium, dork-vs-rock | `c4_*.csv`/`.json` |
| `c5_types.py` | tribal-noun scale, type swaps, taplands | `c5_*.csv`/`.json` |
| `c6_spot.py`, `c7_labelside.py` | riders/timing spot checks; the counterfactual-vs-correlational split | `c6_*.csv`, `c7_labelside.csv`/`.json` |
| `q1_blocks.py`, `q2_attention.py` | pool-query specialization (none) | `q1_*.csv`/`.json`/`.npy`, `q2_*.csv`/`.json` |
| `q3_decode.py` | "The embedding is a card description first…" — decodability table, {X} as one pip, integer collapse | `q3_*.csv`/`.json` |
| `q4_token_geometry.py` | the integer collapse is unordered tokens, not learned diminishing returns — number-line projections of the integer tokens plus the label utility curve by printed power | `q4_token_geometry.csv`, `q4_power_labels.csv` |
| `make_figures.py` | renders the document's figures (channels, memorization, shuffle, keywords, pairs, spells, decode, integers, cost, pip ladder, on-curve) from `--probes-dir` | `2026-08-28-encoder-*.png/.svg` in `--images-dir` |

## Order for a from-scratch rerun

0. `scripts/scorer_probes/forge_hints.py` (for `--forge-hints`), with its
   `--out-dir` a run directory of the encoder's own module tree, such as
   `output/sealed/<gen>/inputs/<YYYY-MM-DD-slug>/`; the battery never reads
   another battery's scorer-probe run
1. `p0_build.py` (everything reads its caches), then `p0b_card_table.py` (the feature table the shared loader merges in)
2. `l_mediation.py` → `l_analyze.py` (CPU; label side)
3. `r1*` / `r2*` (GPU), then `r1r2_derived.py`; `s_*` (CPU; `s_r17.py` before `s_r17b.py`) — independent of each other
4. `c1`–`c13` (GPU, except the label-side `c7`, `c8` and `c13`; `c1` before `c1b` and `c8`; `l_mediation.py` before `c8`), `q1`–`q4`
5. `make_figures.py`

Probes and predictions are checkpoint-specific: a new `--encoder-checkpoint`
(with `--vocab-path`, and `--cards-path` encoded by that encoder) and a fresh
`--out-dir` for `p0_build.py` and everything after it is the intended way to
repeat the study on a future encoder generation. The label-side `l_*` scripts
depend only on the corpus and the card table and rerun unchanged.
