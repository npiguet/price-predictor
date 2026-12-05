# Draft-agent behaviour probes

The probe battery behind
[`experiments/2026-08-29-draft-agent-behaviour.md`](../../experiments/2026-08-29-draft-agent-behaviour.md)
— inference-only analyses of the gen-4 production draft agent and its
predecessors. Nothing here trains anything; every script replays picks that are
already recorded and reads the policy's logits, optionally after editing the
state. Every script writes to `--out-dir`, the run directory, with a `run.json`
there (the **artifact-layout** skill); one battery is one run, every script
getting the same `--out-dir`.

Run from the repo root:
`.venv\Scripts\python.exe -u scripts\draft_probes\<script>.py <flags>`. Every
input path is a required flag; `--help` lists a script's.

## Inputs

The record's run read these (`NAS` is `Y:\Nicolas\mtg\mtg-models-data`):

| flag | input | the record's file |
|---|---|---|
| `--corpus` | the gen-4 agent's yardstick drafts | `NAS\output\draft\gen4\reports\2026-08-08-t2-all-decay0.3\lr1e-5_t2all_decay0.3-yardstick-v-forge-drafts.jsonl` |
| `--cards-path` | converted cards with their 512-dimension embeddings (the scorer probes' `--cards-path`) | not kept; rebuild |
| `--gen1-agent` | gen-1 | `NAS\models\draft\gen1\agent\2026-06-04-l6-lr-decay\l6_lr3e-4_decay_20260604_080249.pt` |
| `--gen3-agent` | gen-3 | `NAS\models\draft\gen3\agent\2026-08-05-t2-all-lr1e-5\lr1e-5_t2_20260805_221050.pt` |
| `--gen4-agent` | gen-4 | `NAS\models\draft\gen4\agent\2026-08-08-t2-all-decay0.3\lr1e-5_t2all_decay0.3.pt` |
| `--gen4b-agent` | the gen-4 sibling | `NAS\models\draft\gen4\agent\2026-08-07-t2-all-no-decay\lr1e-5_t2all_nodecay.pt` |
| `--t3all-agent`, `--t3learner-agent` (d9) | two gen-4 candidates | `NAS\models\draft\gen4\agent\2026-08-08-t3-all-decay0.3\`, `…\2026-08-09-t3-learner-t2-field\` |
| `--forge-hints`, `--card-values`, `--text-pca` | `forge_hints.csv`, `t2_card_values.csv`, `text_pca_512.npz`, made by three scorer-probe scripts into this module's tree (below) | that battery's run directory |
| `--winnability-labels` | winnability labels | `NAS\output\sealed\gen3\reports\2026-05-17-card-win-rates\winnability-labels.txt` |
| `--matches` (d11) | the 1 GB sealed self-play corpus | `NAS\output\sealed\gen3\records\2026-05-10-bo1-embedding\match-outcomes-bo1-embedding.txt` |
| `--p1p1-values` (d10), `--reward-colour` (d11) | d2's `d2_p1p1_values.csv`, d10's `d10_rewardcolour.json` (each optional: absent, its rows are left out) | this battery's run directory |
| `--run NAME CORPUS LOG` (d5, four times) | each gen-4 run's yardstick drafts and training log | `lr1e-5_t2all_decay0.3`, `lr1e-5_t2all_nodecay`, `lr1e-5_t3all_decay0.3`, `lr1e-5_t3learner_t2field_decay0.3`: drafts under `NAS\output\draft\gen4\reports\<run dir>\`, log is `console.log` under `NAS\models\draft\gen4\agent\<run dir>\` |
| `--probes-dir`, `--images-dir` (make_figures) | this battery's run directory; where the figures go | `experiments\images\` for the record |

Before the battery, produce the three scorer-probe files into the draft
module's own tree, one run directory such as
`output/draft/<gen>/inputs/<YYYY-MM-DD-slug>/` given as each script's
`--out-dir` (their other flags as `scripts/scorer_probes/README.md` lists
them):

1. `scripts/scorer_probes/forge_hints.py` → `forge_hints.csv`
2. `scripts/scorer_probes/make_text_pca.py` → `text_pca_512.npz`
3. `scripts/scorer_probes/t2_marginal_values.py` → `t2_card_values.csv`

The draft battery never reads the sealed module's scorer-probe runs.

## Three rules the battery is built around

1. **Every measurement carries a gen-1 column.** Gen-1 is a distillation of
   Forge's drafting AI, so a behaviour gen-1 already has is Forge's and not
   something the reinforcement learning taught.
2. **Only within-state logit contrasts are behavioural.** The policy head is
   invariant to a per-state constant, so every logit is centred inside its own
   state before anything is compared.
3. **Edits preserve token count, and carry a placebo.** Deleting a token block
   changes how many tokens the trunk averages over, which moves the logits on
   its own; blocks are blanked by substitution instead, and read against a
   random substitution of the same size.

## Script → document section

| script | what it feeds | output |
|---|---|---|
| `probe_lib.py` | shared harness: corpus replay through any checkpoint, the state interventions, batched forward passes, CONTEXT-token extraction | — |
| `d1_channels.py` | "It reads its own pool, and nothing else on the table" — count-preserving ablation of every input channel with a size-matched placebo, four checkpoints, split by pack and pick, and each block read against the placebo of its own size in each pack | `d1_channels.json`, `d1_placebo_table.csv` |
| `d2_pickorder.py` | "Half its picks are settled before it looks at the board" — the exact pack-1-pick-1 ranking, the unconditional colour preference, the attribution against the scorer's card values and the encoder's text axes, and how much of the policy is context-free | `d2_pickorder.json`, `d2_p1p1_values.csv`, `d2_p1p1_logits.csv` |
| `d3_exchange.py` | state exchange between agents (feeds the Method section's shared-state note) and the per-pick policy-movement profile behind "The learning went where the reward could see it" | `d3_*.json` / `.csv` |
| `d4_commitment.py` | "Colour commitment hardens across the draft" — donor-pool transplants at seven pick numbers, with an other-colour placebo | `d4_commitment.json` |
| `d5_corpus.py` | "Gen-4 starves the drafter it feeds", build-arounds, and the training-log drift analysis — corpus and log arithmetic only, no GPU | `d5_corpus.json`, `d5_a*.csv` |
| `d6_buildfilter.py` | "The learning went where the reward could see it" — the gen-4 − gen-1 logit residual by within-pack card quality, by colour, and by position in the draft, against a sibling-checkpoint noise floor | `d6_buildfilter.json` |
| `d7_contextprobe.py` | "Gen-1's trunk reads the final score better than gen-4's" — ridge probes on the trunk summary token for the drafter's eventual colours and its final pod-relative reward | `d7_contextprobe.json` |
| `d8_duplicates.py` | "A card already in the pool is worth more, not less" — a two-arm pool edit copying one of two colour- and logit-matched pack cards, with a dose ladder, a third-card placebo and an embedding-similarity split | `d8_duplicates.json` |
| `d9_signatures.py` | "The training step was set by the clip, not by the signal" — the same metrics over six checkpoints of known yardstick margin and cumulative learner picks | `d9_signatures.json` |
| `d10_rewardcolour.py` | "The reward pays for the colours gen-4 takes" — the reward priced per unit of deck colour share, controlled for the deck's card quality by two independent yardsticks and repeated inside each drafting agent's own decks; corpus arithmetic only, no GPU | `d10_rewardcolour.json` |
| `d11_winratecolour.py` | "The colour preference comes from Forge's games" — the same colour pricing on the sealed self-play corpus the encoder and scorer were fitted to, at the card level and at the deck level, against build-method fixed effects and Forge's shipped `draft_rank` as the one non-circular card-quality control; reads `--matches` and needs no GPU | `d11_winratecolour.json` |
| `make_figures.py` | the seven figures embedded in the document, rendered from the JSON/CSV outputs in `--probes-dir` (needs `matplotlib`) | `2026-08-29-draft-*.png` / `.svg` in `--images-dir` |

## Replay fidelity

`probe_lib.iter_corpus_states` builds states with
`draft.domain.draft_state.build_state`, the full-record oracle the live
`OnlineDraftStateTracker` is pinned to. Replaying an argmax corpus through the
checkpoint that generated it reproduces **100 %** of the recorded picks.

The trainers' own walk, `draft.application.draft_pick_states.iter_seat_pick_states`,
reproduces 97.7 % of them. The two disagree only when a card name recurs in a
later pack: `build_state` recomputes a `TAKEN` card's recency from the current
pick number, while the training walk freezes it at the moment the card left the pack.
The probes use `build_state` so that the policy being measured is the one that
was deployed.
