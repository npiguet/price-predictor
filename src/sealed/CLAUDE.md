# `sealed` — sealed-format ML pipeline

Entry point: `python -m sealed <subcommand>` (the package `src/sealed/infrastructure/command_line/`, whose interface is `main` and `build_parser`: each command's parser and runner are in a private module or subpackage of it, the three generated-decks commands in `_decks.py`, shared path flags in `_paths.py`). The package's domain terms are defined in `GLOSSARY.md` beside this file, and the terms it shares with other packages in the root `GLOSSARY.md`. The sealed pipeline is built around the sealed encoder; the price encoder is a valid alternate card encoder via `--encoder-checkpoint`. `sealed` imports `cards`, `forge_runner` and `run_files`, and from `price_predictor` only the price transformer (its config, network and checkpoint loader) and `build_printing_data_map`; none of them imports `sealed`.

This file lists the rules to respect and the file formats. It does not describe the commands:

- Flags, defaults and what each run logs: each subcommand's `--help`.
- What each stage specifies: `specs/2026-03-28-sealed-deck-picker.md`, `specs/2026-04-23-distributed-match-generation.md`, `specs/2026-04-27-encoder-fine-tuning.md`, `specs/2026-05-03-card-winnability-pretraining.md`, `specs/2026-05-19-deck-picker.md`.
- Why, and every benchmark: the sealed records under `experiments/`.

## Topic files — read on demand

None of these loads by itself. Read a topic file in full when its condition is met.

| Read | Before |
|---|---|
| `docs/card-embeddings.md` | running or changing `encode-cards`, or anything that reads the `.npz` card embeddings |
| `docs/match-outcomes.md` | running or changing `match-outcomes`, its supervisor or its workers |
| `docs/training.md` | running or changing `build-vocab`, `train-encoder`, `train-scorer` or `train-picker` |

## Subcommands

- `build-vocab` — writes the sealed-side tokenizer vocabulary (`docs/training.md`).
- `train-encoder` — trains the sealed encoder on per-card winnability labels aggregated from `cards-played.txt`, with an MLM auxiliary loss (`docs/training.md`).
- `encode-cards` — writes one `.npz` embedding per converted card, beside it or in the `--card-embeddings-path` tree (`docs/card-embeddings.md`).
- `generate-pools` — Java `PoolMain`; writes sealed pools (§ Pools and decks).
- `build-decks` — deck search with the scorer builds one 40-card deck per pool (§ Pools and decks).
- `match-outcomes` — long-running supervisor over Java `MatchWorkerMain` workers; plays matches and appends the two corpora (`docs/match-outcomes.md`).
- `train-scorer` — trains the deck scorer on `match-outcomes.txt` (`docs/training.md`).
- `playtest-scorer` — the scorer playtest: plays the scorer's decks against the forge-best decks of fresh pools.
- `train-picker` — trains the deck picker by REINFORCE against the training scorer (`docs/training.md`).
- `pick-decks` — the picker's inference counterpart to `build-decks` (§ Pools and decks).
- `analyze-generated-decks` — composition statistics over generated-decks files.

## Where things are

`(pkg)` is a package with private `_modules`; the others are single modules. In brackets, the command an entry serves.

```
domain/                       the pipeline's concepts, with no file, flag or JVM in them
  card_embedding_layout.py    what each slot of a card embedding holds
  card_encoder/        (pkg)  turning a converted card into its card embedding: the sealed encoder model, the deterministic features
  deck/                (pkg)  a sealed pool, a deck built from it, and the basic lands that complete it
  deck_scorer.py              the deck scorer: the model that gives a deck its deck score
  deck_search/         (pkg)  building a deck by search with the deck scorer
  deck_picker.py              the deck picker: the model that ranks a pool's cards, and the pick walk that reads a deck off it
  match/               (pkg)  what a match leaves behind: its outcome, its cards-played rows, a scorer playtest's win rates
  collection_settings/ (pkg)  what a collection run asks of its workers: the effect-record caps, the directed-fork needs and the fork probability that follows from them

application/                  what the pipeline does
  deck_building/       (pkg)  a builder (deck search or deck picker) turns pools into decks; scoring and listing decks [build-decks, pick-decks]
  winnability_labels/  (pkg)  each card's winnability labels, counted from the cards-played corpus, and the winnability-label file
  card_embedding_probes.py    how much of each winnability label is linearly readable from a card embedding [effects evaluate-effect-model, probe scripts]
  train_encoder/       (pkg)  trains the sealed encoder on winnability labels [train-encoder]
  train_scorer/        (pkg)  trains the deck scorer on the match-outcomes corpus, Phase A and Phase B [train-scorer]
  train_picker/        (pkg)  trains the deck picker against the training scorer [train-picker]
  match_outcomes.py           plays matches on a worker pool and appends the two corpora [match-outcomes]
  playtest_scorer.py          the scorer's decks against the forge-best decks of fresh pools [playtest-scorer]
  encode_cards.py             writes the card embedding of every converted card [encode-cards]
  build_vocab.py              writes the sealed vocabulary [build-vocab]
  analyze_generated_decks.py  composition statistics of generated decks [analyze-generated-decks]

infrastructure/               files, checkpoints, JVMs and the command line
  card_files/          (pkg)  where a converted card and its embedding are on disk
  corpus_files/        (pkg)  the line formats of the pools, generated-decks, match-outcomes and cards-played files
  checkpoints/         (pkg)  the .pt files of the sealed encoder, the deck scorer and the deck picker
  scorer_training_examples.py a match outcome as the tensors the scorer trains on
  forge_workers/       (pkg)  the Forge JVMs: match workers, pool generation, forge-best decks, the playtest's round robin [generate-pools]
  collection_flags/    (pkg)  the collection flags match-outcomes shares with the effects collectors
  trainer_resume.py           what a resumable trainer flag takes, and what a trainer records for a resumed run
  command_line/        (pkg)  the parser and runner of every subcommand
```

## Rules for any work in the package

- `sealed` never imports `effects`. The two places they meet are plain data: the `--exclude-cards` name list that `python -m effects holdout-cards` writes, and the collection caps, whose values, defaults and property names are defined once in `domain/collection_settings/` (`CollectionCaps`) and whose flags are in `infrastructure/collection_flags/`, both imported by `effects`.
- The composition engine in `application/analyze_generated_decks.py` is reused by `draft analyze-generated-decks`.
- `domain/`, `application/` and `infrastructure/` are folders of entries, each a package or a single module whose `__all__` is its interface (each folder's `__init__.py` lists them). Code outside a package imports those names from the package, never from a `_module` inside it; only the package's own test folder, `tests/unit/sealed/<layer>/<package>/`, reaches its private modules. `tests/unit/sealed/test_domain_boundaries.py`, `test_application_boundaries.py` and `test_infrastructure_boundaries.py` hold each interface, the directions packages import each other in, and the entries that load no torch. Widening an interface is a change to that test.
- A new command's code goes in the `application/` entry named like the command; what several commands share is named for the glossary's concept.
- Every subcommand that writes files keeps a `run.json` run manifest in its run directory (`.claude/skills/artifact-layout/SKILL.md`), declared in `RUN_MANIFESTS` in `infrastructure/command_line/_main.py`: `match-outcomes` records in `--effect-records` when given, else in `--outcomes-dir`, `encode-cards` in its `--card-embeddings-path` directory, else in the `--cards-path` tree it writes beside, and `train-scorer` and `train-picker` in their `--checkpoint-dir` (on `--resume`, by default the directory the resumed run recorded, where it writes its checkpoints).
- Paths follow the `artifact-layout` skill: every input and output path is a required flag, and no flag defaults to a location under `output/` or `models/`. A resumable trainer (`train-scorer`, `train-picker`) inherits the paths it needs from its `--resume` checkpoint, and refuses a fresh run without them (exit 2, naming the flags). `encode-cards` takes exactly one of `--encoder-checkpoint` and `--scorer-checkpoint`; `match-outcomes` takes `--outcomes-dir` or `--effect-records`.
- The scorer's and the picker's input width is the width of stored card embeddings, never a flag (`docs/card-embeddings.md`).
- A random set is drawn by a Java worker, never in Python, so the package keeps no sealed-legal set list: where the rule lives is in `forge-connector/CLAUDE.md`.

## Pools and decks

- `--exclude-cards <file>` names cards no booster may contain. Each is redrawn within its own rarity slot, so pool size and rarity structure are unchanged.
- On `generate-pools` the flag depletes a pools file, for the consumers that read one. The effect model's depleted collection run needs the same flag on `match-outcomes`, whose workers open their own pool per match and read no pools file.
- `--label` is required on `build-decks` and `pick-decks`. It is read back by `match-outcomes` as the `method_A`/`method_B` tag of every match that plays the deck.
- `pick-decks` skips pools with fewer than 23 embeddable cards.

## Corpus file formats

Append-only data contracts spanning the Java writers and the Python readers — no single source file teaches a whole one, and a mismatch silently corrupts a corpus that cannot easily be rebuilt.

**Match outcomes** (`match-outcomes.txt` in `match-outcomes --outcomes-dir`): one line per match, ten semicolon-separated fields `timestamp;run_id;set_code;method_A;method_B;deck_A;deck_B;games;play;duration_s`. `timestamp` is ISO 8601 UTC, `run_id` is a UUID identifying the supervisor invocation, `set_code` is the MTG set both pools were drawn from, `method_A`/`method_B` are build methods (`forge-best`, `forge-3sub`, `forge-8sub`, `random`, or the per-deck label set by `build-decks --label` when the deck came from a generated-decks file), `deck_A`/`deck_B` are pipe-separated lists of 40 Forge canonical card names (duplicates repeat), `games` is the per-game winner sequence (`AA`, `ABA`, `ABABABA`, etc. — length depends on `--best-of`, between `ceil(N/2)` and `N` chars), `play` is the per-game play-first sequence (same length), and `duration_s` is the match wall-clock duration in whole seconds. See `specs/2026-03-28-sealed-deck-picker.md` §Phase 0 Step 4 for full details.

**Cards played** (`cards-played.txt`, beside `match-outcomes.txt`): one line per played game, eleven semicolon-separated fields `timestamp;run_id;set_code;method_A;method_B;cards_played_A;cards_played_B;cards_not_played_A;cards_not_played_B;winner;starter`. `timestamp`/`run_id`/`set_code`/`method_A`/`method_B` mirror the parent match's row (joinable by `run_id` plus positional offset within a `(run_id, set_code, method_A, method_B)` group). The four card-list columns are pipe-separated **sets** of distinct card names (no duplicates within a column; basic lands excluded by the writer). For a side X, `cards_played_X` and `cards_not_played_X` are disjoint — if any copy of a card was played, the name appears only in `cards_played_X`. `winner` and `starter` are single chars `A`/`B` matching the corresponding chars of the parent's `games`/`play` strings. Trailing partial lines are tolerated by readers (JVM-crash-mid-write recovery).

**Pools** (`pools.txt` in `generate-pools --pools-path`): one pool per line, `SET_CODE;Card1|Card2|...|CardN`, basics excluded. The set-code prefix lets downstream tools (`build-decks`, self-play `match-outcomes`) honor same-set constraints.

**Generated decks** (`build-decks --output`, `pick-decks --output`): one finished 40-card deck per line, `LABEL;SET_CODE;Card1|Card2|...|Card40`. Concatenating several generated-decks files with different labels into one self-play corpus is supported. A steered altered-card round's deck, written by the `effects` collectors, adds a fourth column, the rule the deck is aimed at: `LABEL;SET_CODE;Card1|...|Card40;RULE`; a card name never holds `;`. `GeneratedDecksWriter` and `read_generated_decks` (`sealed.infrastructure.corpus_files`) write and read the line in Python, `GeneratedDecksIndex` reads it in the connector.

**Winnability-label file** (`train-encoder --winnability-labels-output`): a Python-only snapshot for inspection, with a header row. A cell whose slice denominator is zero is written as the empty string in both its raw and shrunk columns, which distinguishes "no signal" from "neutral signal". Cards never seen in a deck are excluded. Its readers outside `sealed` (`effects evaluate-effect-model --winnability-labels`, the probe scripts) go through `application/winnability_labels.load_labels`, which refuses a file whose header lacks any column of `LABEL_FILE_COLUMNS` (exit 2). The writer takes its header from the same tuple.

## Model artifacts

Each training run writes its checkpoints (a rolling `latest` beside the trainer's own best or timestamped files) to its run directory, `models/sealed/<gen>/<model>/<run>/` (`encoder`, `scorer`, `picker`): `train-encoder --model-output`, `train-scorer --checkpoint-dir`, `train-picker --checkpoint-dir`.
