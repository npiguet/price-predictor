# `draft` — draft-agent ML pipeline

Entry point: `python -m draft <subcommand>` (the package `src/draft/infrastructure/command_line/`, whose interface is `main` and `build_parser`: each command's parser and runner are in a private module of it, shared flags and checks in `_common.py`). A draft agent in three generations: gen-1 imitation of Forge's draft AI, gen-2 RL self-play fine-tuning, gen-3 online self-play GRPO. The model is a two-headed Set Transformer, an imitation **policy** over the cards in the current pack plus a Monte-Carlo **critic** on a context token. `draft` **imports from** `sealed`, `cards`, `forge_runner` and `run_files`, never the reverse, and adds only the genuinely new logic (booster→state geometry, typed-token state, the two-headed model, the Java draft worker). The package's domain terms are defined in `GLOSSARY.md` beside this file, and the terms it shares with other packages in the root `GLOSSARY.md`.

Every subcommand that writes files keeps a `run.json` run manifest in its run directory (`.claude/skills/artifact-layout/SKILL.md`), declared in `RUN_MANIFESTS` in `infrastructure/command_line/_main.py`; every trainer records in its `--checkpoint-dir` (on `--resume`, by default the directory the resumed run recorded). Paths follow the `artifact-layout` skill and every one is a required flag, with no default: a fresh offline trainer without `--drafts-path`, `--cards-path` or `--checkpoint-dir` exits 2 (a resumed run inherits what its checkpoint recorded), and `--picker-checkpoint` is required exactly when `--build-method picker` needs it. Every reader of the `.npz` card embeddings takes `--card-embeddings-path` (`src/sealed/docs/card-embeddings.md`).

## Topic files — read on demand

This file holds what applies to any work in the package. The rest is in `src/draft/docs/`, and none of it loads by itself. Read a topic file in full when its condition is met.

| Read | Before |
|---|---|
| `docs/generating-drafts.md` | running or changing `generate-draft-data`, model-piloted drafter play, `validate-builder` or `analyze-generated-decks` |
| `docs/training-runs.md` | running or changing `train-draft-agent`, `train-draft-agent-rl` or `train-draft-agent-online`; reading an anchor margin; pairing a corpus with a checkpoint |
| `docs/draft-games.md` | running or changing `play-draft-games`; comparing agents by games won; anything about `forge-native` |

Where the rest lives:

- Flags and defaults: each subcommand's `--help`.
- What each generation specifies: `specs/2026-05-28-draft-agent.md`, `specs/2026-06-04-draft-agent-live-play.md`, `specs/2026-06-10-draft-agent-gen2-rl.md`, `specs/2026-08-04-draft-agent-gen3-online-grpo.md`, `specs/2026-08-09-draft-game-evaluation.md`.
- Why: `experiments/2026-05-30-draft-agent-design.md`, `experiments/2026-06-10-draft-agent-gen2-design.md`, `experiments/2026-06-15-draft-agent-gen3-online-grpo-design.md`.

## Subcommands

- `generate-draft-data` — Python supervisor plus Java `DraftWorkerMain`; drafts whole pods, builds and scores every drafter's deck, appends to `drafts.jsonl`. A trained agent can pilot drafters.
- `train-draft-agent` — gen-1: imitation policy and critic, trained jointly from a drafts corpus.
- `train-draft-agent-rl` — gen-2: on-policy policy-critic fine-tuning over a corpus the reference checkpoint generated.
- `train-draft-agent-online` — gen-3: one in-process generate → update → discard loop.
- `analyze-generated-decks` — deck composition and `deck_score` summary for one agent's drafters of a drafts corpus.
- `play-draft-games` — plays matches between drafters of the same pod; the measure that is not a function of the deck scorer.
- `validate-builder` — picker-versus-deck-search diagnostic, run once per picker/scorer pair to choose `--build-method`.

## Where things are

`(pkg)` is a package with private `_modules`; the others are single modules. In brackets, the command an entry serves.

```
domain/                       what a draft is, with no file, process or flag in it
  agent_mix.py                agent names, and the LABEL:WEIGHT mix a pod is drawn from
  draft_record.py             a recorded draft, the geometry its booster order pins, each drafter's pod-relative reward
  pick_state/          (pkg)  what a drafter has seen at one pick, as typed tokens: from a record, or live, pick by pick
  agent_model.py              the policy-and-critic model, the padded batch it reads, the scale of its critic

application/                  what the pipeline does
  generate_draft_data/ (pkg)  drafts pods with a resident Forge worker, builds and scores every drafter's deck [generate-draft-data]
  piloted_drafters/    (pkg)  a trained agent making a drafter's picks in a live draft
  train_draft_agent/          the three trainers, and what only they share
    imitation/         (pkg)  gen-1: imitation policy and Monte-Carlo critic [train-draft-agent]
    rl/                (pkg)  gen-2: policy-critic RL on a recorded corpus [train-draft-agent-rl]
    online/            (pkg)  gen-3: generate, update, discard [train-draft-agent-online]
    _examples.py              what their batches are built from, and the draft-disjoint split
    _schedule.py              the learning rate, and the stall count that decays it or stops a run
  play_draft_games.py         matches between the decks of one pod's drafters [play-draft-games]
  validate_builder.py         the picker-versus-deck-search diagnostic [validate-builder]
  analyze_generated_decks.py  one agent's decks and deck scores [analyze-generated-decks]
  progress_log.py             the timestamped line the long commands print, and durations

infrastructure/               files, checkpoints, JVMs and the command line
  command_line/        (pkg)  the parser and runner of every subcommand
  agent_checkpoints.py        a draft agent's .pt file: loaded for play or as a trainer's start, and the ones a run writes
  drafts_corpus.py            drafts.jsonl: one record per line, appended and read back
  draft_worker/        (pkg)  the Java DraftWorkerMain: its launch and the lines it exchanges
  draft_game_worker/   (pkg)  the Java DraftGameWorkerMain: its launch and its pod table
```

- Each entry's `__all__` is its interface. Code outside an entry imports those names from the entry, never from a `_module`; only the entry's own test folder, `tests/unit/draft/<layer>/<entry>/`, reaches its private modules. `tests/unit/draft/test_domain_boundaries.py`, `test_application_boundaries.py` and `test_infrastructure_boundaries.py` hold each interface, the import directions and the entries that load no torch. Widening an interface is a change to that test.
- Import a trainer from its own subpackage (`draft.application.train_draft_agent.rl`): the parent re-exports nothing, so importing one trainer loads no other. `_examples.py` and `_schedule.py` are private to the three.
- `command_line` is the only infrastructure entry that imports `draft.application`, and it does so when a command runs, so that `--help` and a refused flag load no torch.

## Agent names

- An agent name names how a drafter drafts. `forge-full` is pure Forge AI; `forge-r30` and `forge-r100` replace 30% and 100% of that drafter's picks with uniform-random legal picks. `--agent-mix` is a categorical sampled independently per drafter. Any other agent name must be listed in `-Ddraft.external.agents`; the worker refuses a mix with an unknown label at start, naming it (`DraftAgent.requireKnown`).
- A model-piloted drafter's `agent` is just the agent name its checkpoint was bound to.
- An agent name never names deck building. Every drafter's deck in a drafts corpus is built by this project's deck picker or deck search, because `generate-draft-data` never calls Forge's own deck builder. Every drafter is built and scored on the same scale.
- `forge-native` exists only in `play-draft-games`: full-strength Forge drafting with Forge's own `BoosterDeckBuilder` building the deck too, so it alone is Forge end to end.

## Corpus file formats

Append-only data contracts spanning the Java writers and the Python readers — no single source file teaches a whole one, and a mismatch silently corrupts a corpus that cannot easily be rebuilt.

**Drafts** (`drafts.jsonl`, `generate-draft-data --output-path`): one self-contained JSON record per line, append-only; readers tolerate a trailing partial final line and refuse, with exit 2, a record missing a field, naming it (`MissingDraftField`, `infrastructure/drafts_corpus.py`). Each record has `draft_id`, `run_id`, `timestamp` (ISO 8601 UTC), `drafters` (length `pod_size`, `drafters[i]` the drafter at seat `i`; each `{agent, deck (40 names incl. basics, or [] on failed build), deck_score (scorer scalar, or null on failed build)}`), and `boosters` (length `pod_size × packs`; each `{set_code, picks}` where `picks` is the cards drafted from that physical pack in pick order, fully drained to `pack_size`). The booster *ordering* pins all geometry: `pack_number(k)=⌊k/pod_size⌋+1`, `opening_seat(k)=k mod pod_size`, and the pick at offset `j` of `boosters[k]` was made by seat `(opening_seat + j·dir_p) mod pod_size` with `dir_p=+1` for packs 1 & 3 and `−1` for pack 2 — so any drafter's full observation history reconstructs from the record alone (`DraftGeometry`, `domain/draft_record.py`).

- The schema is the same across the three generations. No field says which checkpoint generated a corpus.

**Draft games** (`draft-games.txt`, `play-draft-games --output-path`): the same ten-field match-outcome format as the sealed `match-outcomes.txt` (`src/sealed/CLAUDE.md` § Corpus file formats), one row per match, written by `play-draft-games`.

- `method_A`/`method_B` carry the two drafters' agent names; `run_id` is the `play-draft-games` invocation.
- Both decks of a row were drafted in the same pod, but the format has no field for pod identity.
- It is kept in a separate file from the sealed corpus on purpose: these are draft-pool matches, and `train-scorer` and `train-encoder` must not read them.
- Tally with `python scripts/analyze_winrates.py <run dir>/draft-games.txt --cards-path <converted cardsfolder>`.

## Model artifacts

Checkpoints live in the trainer's `--checkpoint-dir`, a run directory under `models/draft/<gen>/agent/`. The best checkpoint of an offline run is the one with the lowest validation loss; of a gen-3 online run, the one with the highest anchor margin. All three trainers write the gen-1 payload format; the RL trainers add `rl_metadata`.
