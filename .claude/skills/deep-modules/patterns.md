# Registry of deepening patterns

Leaks found in this repo's deep-module passes, and the interface shape that hid them. Use it in
step 3 of the skill: for each exported name, read how callers use it, match the symptom here, and
apply the fix shape. After a pass, add each new pattern (or a new example of an old one) with its
commit, and update the `Seen` counts in the index. Passes so far: `sealed.infrastructure`
(2026-12-21/22), `sealed.application` and `sealed.domain` (2026-12-22), `price_predictor`, split into
`cards`, `forge_runner`, `run_files` and `price_predictor` (2026-12-22), `draft` (2026-12-23).

Each entry: **symptom** (what callers do that gives the leak away), **fix** (the interface that
hides it), **example** (package, commit), **watch out**.

## Index

`Seen` counts the distinct leaks of this kind found so far, over all passes; copies of one leak
in several callers count once. `Where` lists them by package. After each pass, raise the counts
and extend `Where` (or add a row); a pattern seen often is worth checking first in the next pass.

| # | Pattern | Symptom in one line | Seen | Where |
|---|---|---|---|---|
| 1 | Built object instead of payload | Callers rebuild objects from what a loader returns | 6 | checkpoints: scorer, picker, card encoder; price_predictor: the sklearn model, the price transformer; draft: the agent, rebuilt from its payload by three trainers |
| 2 | Typed value object, converted at the edge | A mapping of wire names crosses the boundary and is parsed back | 2 | forge_workers: collection caps; worker_pool: the stop properties |
| 3 | Slot object instead of path pairs | Callers receive paths and do `exists()`/read/write themselves | 1 | card_files: embedding slots |
| 4 | Owner keeps its defaults | Several callers compute the same `x or y` fallback | 3 | card_files: embeddings beside the cards; command_line: `encode-cards` manifest directory; price_predictor: the model version (file stem, folder name or a literal, per caller) |
| 5 | Writer object owns the format and resume | The package returns a formatted line; callers own open mode, newline, resume | 1 | corpus_files: generated decks |
| 6 | One format, one writer, one reader | Another package writes the same file format by hand | 1 | corpus_files: effects coverage decks |
| 7 | One-call resolver for a repeated call sequence | Several callers repeat the same 4–5 calls in the same order | 7 | trainer_resume; application: deck building; winnability labels in three scripts; forge_runner: classpath, then command, before staging is cleared; price_predictor: the MTGJSON join; cards: brace mana cost to `ManaCost`; draft: corpus to pod table |
| 8 | Writer beside its reader | The code writing a record lives in another layer than the code reading it | 5 | trainer_resume: training_config; forge_workers: the playtest round robin; conversion_record: `convert`'s record; draft: the worker's marked lines, the online trainer's round lines |
| 9 | Run-files object owns names and save order | Callers name checkpoint files and decide what is saved first | 5 | checkpoints: scorer, picker; the scorer's file names (`84e94528a`); worker_pool: a run's slot logs; draft: `agent_checkpoints` |
| 10 | Shared helper with the variance left outside | The same algorithm is copied across packages with small differences | 6 | card_files: embedding table; draft: missing-cards sample; the padded batch, the learning-rate decay, the timestamped log line, the device choice |
| 11 | Flag group: register + validate into a value object | Callers add flags one by one and run several `*_error(args)` checks | 2 | collection_flags; worker_pool: the stop flags |
| 12 | Composition root package | Tests import `run_*` and `_parse_*` from CLI modules | 3 | command_line; price_predictor: command_line; draft: command_line |
| 13 | Merge adapters that drive the same thing | Two connectors launch the same worker | 1 | forge_workers: pool + playtest |
| 14 | Delete surface only tests use | Parameters, fields or methods with no production caller | 10 | card_files: locator `tree=`/`script_file()`; `EncodeCardsConfig` paths; application: `validation_fraction`, `_count_output_lines`; forge_workers: playtest timeouts; worker_pool: `PoolOptions` intervals and the supervisors' pass-throughs; price_predictor: `TrainingExample`; draft: `sample_agents`, the registry's `pack_size` check, the labeler's per-pool fallback |
| 15 | Drop pass-through re-exports | A package re-exports another package's name | 4 | `BASIC_LAND_NAMES`; `count_complete_lines_and_truncate_partial`; domain: `COLOR_ORDER` for `WUBRG`; run_files: `write_atomically` through `torch_checkpoint` |
| 16 | Give the method instead of the attribute | A caller reads `obj._private` | 2 | card_files: `_cards_path`; application: a script calling two use cases' private methods |
| 17 | One general-purpose entry instead of twins | One exported name per kind (scorer, picker) for the same shape | 2 | checkpoints (`cb66be430`, `84e94528a`); application: search and picker behind one `Builder` |
| 18 | Un-export what callers neither build nor read | An exported type callers only name in a hint, or fill once as an argument bag | 8 | checkpoints: `*Snapshot`; forge_workers: `WorkerRecords`, `WorkerStopProtocol`; application: the results of `train-scorer`, `train-picker` and `encode-cards`; price_predictor: the results of its loaders, training and evaluation; draft: `DraftAgentSnapshot`, `BuildOptions` |
| 19 | Fix at construction what is fixed for the lifetime | Every call passes the same model, optimizer, directory | 4 | checkpoints: snapshots per save; trainer_resume: `load` per call; application: `Builder`, `WinnabilityLabelTable` |
| 20 | Stateless class with one method → a function or a method of its argument | Callers build an object only to call one method on it | 19 | forge_workers: `MatchWorkerConnector`; checkpoints: `SealedEncoderStore`; application: the use-case classes; price_predictor: four use-case classes; draft: four use-case classes, the checkpoint store, two worker connectors |
| 21 | Derive a list written twice | Two lists in each caller that must agree (one a subset of the other) | 4 | trainer_resume: resumable paths and manifest inputs; domain: cap defaults; price_predictor: the label file's columns; cards: the tokenizer's reserved tokens |
| 22 | Return the shape, not files in an order | A convention about line order or file names is known in several layers | 1 | forge_workers: the playtest round robin |
| 23 | Resume from what the file says | A resumed run skips as many inputs as there are lines | 1 | application: `generate_decks` |
| 24 | Name the input instead of guessing it beside another | A file is looked for next to the file a flag names | 1 | application: Phase B's vocabulary |
| 25 | A layer that only forwards goes | A module calls one method of the layer below and nothing else | 1 | application: `generate_pools.py` |
| 26 | Group for the map, keep the main module's import path | A flat folder whose names do not say what each file is part of | 2 | domain: `deck`, `match`, `deck_search`, `card_encoder`, `collection_settings`; draft: `application`, 45 flat modules |
| 27 | Shared code leaves the package it piled up in | Most importers of a package use code that is not about its subject | 4 | price_predictor: `cards`, `forge_runner`, `run_files`, and three modules moved to `sealed` |
| 28 | A stream object for the second driver | A use case drives another one through its private methods | 1 | draft: the online trainer over the draft supervisor |

Anti-patterns, rejected in review: at the end.

## 1. Built object instead of payload

- **Symptom:** the loader returns the stored fields (`config`, `model_state_dict`,
  `optimizer_state_dict`, `epoch`). Every caller writes `Model(ckpt.config);
  load_state_dict(...)`, computes `epoch + 1`, moves optimizer state to the device, and sniffs the
  payload to tell kinds or phases apart (`encoder_state_dict is not None`, `"n_pool_queries" in
  config`).
- **Fix:** `load_scorer(path, device) -> DeckScorer` for inference; `load_scorer_checkpoint(path)
  -> ScorerCheckpoint` for resuming, with the model already built, `.phase`, `.next_epoch` and
  `.restore(optimizer, device)`. The kind dispatch exists only inside the package.
- **Example:** `sealed.infrastructure.checkpoints`, `ee194c1bf`.
- **Watch out:** done naively this doubles the interface (6 → 12 names in `ee194c1bf`: a loader, a
  checkpoint type, a run-files type and a snapshot type per model kind). Hiding the knowledge is
  half the job; fold the names back with patterns 17–19. A checkpoint the new
  code writes must load and resume in the new code; old files needn't.
- **Example:** `serve` built two dicts (`model`, `config`, `model_version`) that the service took apart,
  and `predict` repeated the inverse transform and the rounding: `SklearnPriceModel.load(path)
  .estimate(card)`, `PriceTransformerPredictor.load(dir, tokenizer).estimate(text)`, `fd51d8612`,
  `f76b577eb`. Two objects, not one protocol: they read different inputs.
- **Example:** three draft trainers and the live drafters rebuilt the agent from its payload, each with
  its own checks: `load_agent(path, device)` for play, `load_checkpoint(path) -> AgentCheckpoint` with
  `.model` and `.frozen_copy()` for training, `8f7f9e45c`. The payload is plain data, read with
  `weights_only=True`.
- **Watch out:** the order in which models are built draws from the global RNG, so a loader that builds
  one more, or earlier, changes what a training learns. Compare the trained weights bit for bit.

## 2. Typed value object, converted at the edge

- **Symptom:** a typed object is serialised to wire names (`Mapping[str, object]` of JVM `-D`
  properties) before it crosses a boundary, and the receiver parses it back (`== "true"`, dict
  merges, a readers table).
- **Fix:** pass the typed object (`CollectionCaps`); the adapter that talks to the wire converts
  at the last moment (`as_system_properties()`), and the manifest writer asks for its own form
  (`as_document()`). The wire names become private to one module.
- **Example:** `forge_workers` caps, `b607c125f`.
- **Watch out:** manifests (`run.json`) must keep their keys and values; member order may move,
  so say so.
- **Example:** the pool named one worker's `-D` stop properties; they are written with that worker's
  other properties and the pool gives the paths, `15e8598dc`.

## 3. Slot object instead of path pairs

- **Symptom:** the package yields `(txt_path, npz_path)` pairs or `expected_path(name, ".npz")`;
  callers check `exists()`, read one file and write the other.
- **Fix:** yield a slot: `EmbeddingSlot` with `.label`, `.encoded`, `.text()`, `.save(embedding)`.
  Extensions, layout and the atomic write stay inside.
- **Example:** `card_files.ConvertedCards.embedding_slots()`, `f19dea4cb`.

## 4. Owner keeps its defaults

- **Symptom:** the same fallback in several callers: `card_embeddings_path or cards_path`.
- **Fix:** the constructor takes the optional value and applies the default itself
  (`ConvertedCards(cards_path, *, card_embeddings_path=None)`).
- **Example:** `f19dea4cb`.
- **Example:** one copy survived the first pass in `command_line/_main.py`; `converted_cards(args)`
  builds the locator from the flags and the manifest asks it for its directory, `c0fe8421c`.
- **Watch out:** grep for the expression after the move.
- **Example:** the commands and the service made up a model's version from its path, so the rolling copy was reported as
  `latest`; the store writes the version into the file and holds the one fallback, `fd51d8612`.

## 5. Writer object owns the format and resume

- **Symptom:** the package exports `format_x(...) -> str` "without newline"; callers choose the
  open mode, buffering, newline, and count lines to resume.
- **Fix:** a context-manager writer: `GeneratedDecksWriter(path, label, *, resume=False)` with
  `.already_written` and `.write(...)`. It validates its arguments in the constructor (define the
  error out of the write path).
- **Example:** `corpus_files`, `87ae5005a`.

## 6. One format, one writer, one reader

- **Symptom:** another package writes the same file format by hand, often with an extra column
  the reader does not know.
- **Fix:** route that writer through the owner's writer, and teach the reader the extra field.
  Finding the second writer often finds a bug: the reader folded a fourth `RULE` column into the
  last card name.
- **Example:** effects coverage decks through `GeneratedDecksWriter`; reader fix `7ce11053f`.

## 7. One-call resolver for a repeated call sequence

- **Symptom:** four callers repeat load → check → find missing → resolve → `Config(**resolved)`,
  each with its own wrapper class and its own copy of the error message.
- **Fix:** one object, one call: `ResumableFlags(names, *, paths, required_paths,
  required_entries).resolve(args, config_cls, load) -> Resumed`, raising one `ResumeRefused`
  naming the flag or entry. The refusal order is inside.
- **Example:** `sealed.infrastructure.trainer_resume`, `aa8619be6`.
- **Watch out:** callers that import their config class lazily cannot pass it to a module-level
  constructor: put it in the call, or (pattern 19) fix a heavy-to-import dependency at
  construction as a lazy callable (`load=_load_checkpoint`, a three-line function importing
  inside). Characterise every refusal and their precedence.
- **Example:** seven sites filtered the embeddable cards, checked the 23-card minimum, built the
  picker's tensors and added the basic lands. `Builder.searching(scorer, cards)` and
  `Builder.picking(checkpoint, cards)` give `can_build`, `build` and `build_many`, `72786b4b6`,
  `65201fd1f`. Three scripts rebuilt the trainer's labels from its private functions:
  `WinnabilityLabelTable.from_games(...)`, `fd450f468`.
- **Watch out:** a batched call is not bit for bit the single one (padding changes the last
  digits). Keep one method per behaviour and let each caller keep the one it had.
- **Example:** four callers read MTGJSON and handed the two maps to a loader; the loaders take the paths,
  `a7a04cef5`. `build_jvm_command` builds the classpath itself, so a missing JAR is refused before
  anything is cleared, `7e7478a03`. `ManaCost.parse(convert_mana_cost(raw))` is
  `ManaCost.parse_braces(raw)`, `e5db5e763`.

## 8. Writer beside its reader

- **Symptom:** the record format's reader is in one package, its writer (`_build_training_config`)
  copied in each application module.
- **Fix:** move the writer next to the reader (`recorded_config(config)` in `trainer_resume`), so one
  module owns the format.
- **Example:** `aa8619be6` (three copies gone).
- **Example:** the playtest wrote its matches files in `application`, and `domain` read their
  outcomes; both are `forge_workers/_round_robin.py`, `c8fe9f845`.
- **Example:** the `convert` command digested, compared and wrote the record every collector reads;
  `convert_and_record(convert, run_dir, sources, outputs)` wraps the run, `da452d67a`.
- **Example:** the draft supervisor parsed the worker's stdout and wrote its stdin itself;
  `DraftWorker.events()`, `.answer(request, card)`, `.abort(request)`, `.stop()`, `8529b9620`.

## 9. Run-files object owns names and save order

- **Symptom:** callers name `latest`/`best` files and decide what is written first. Ordering
  spread across callers is where bugs hide: the scorer wrote `latest` with the previous best
  before updating it.
- **Fix:** one run object owns the names and the order. The names must be built inside, from
  what the run actually holds (the model's own config): file names computed by the caller's
  config leak the naming and go stale when the config differs from the model (a run started
  from another checkpoint: bug `12c9cdf51`). The same holds for the recorded config: its
  architecture entries come from the model saved beside them. Training settings that are not in
  the model (learning rates) still come from the trainer's config, read by field name.
- **Example:** `RunCheckpoints(config, model, optimizer, card_encoder=None)`, `84e94528a`.
- **Example:** bug `e345cbcd3`, then `ee194c1bf`.
- **Example:** callers named slot logs, marked their ends and scanned them after the pool had written its
  own status lines into one: `WorkerLogs` owns names, mark and order, `6418a8cba`.

## 10. Shared helper with the variance left outside

- **Symptom:** "load each distinct card once, remember the missing ones, give rows indices" copied
  five times across sealed and draft, each with small differences.
- **Fix:** one class holding only the common part (`CardEmbeddingTable(cards)` with `row`, `load`,
  `clear`, `matrix`, `missing`); each caller keeps what is truly its own (its log line, its flags,
  its empty-table shape). Accept a protocol (anything with `embedding(name)`) rather than the
  concrete class, so tests can pass fakes.
- **Example:** `e78ec10a8`.
- **Watch out:** small differences can be load-bearing (a per-round loader keeps the width it
  learnt: `clear()` instead of a fresh table). Characterise every copy's output.
- **Example:** the padded batch and the seven-argument model call, once per trainer and once in live
  play: `PickBatch`, which the model takes whole, `babee564f`; `LearningRate`, `progress_log` and
  `select_device`, `96a94ca9a`.

## 11. Flag group: register + validate into a value object

- **Symptom:** callers call `add_cap_flags`, `add_directed_fork_flags`, `rule_list`, then
  `caps_from_args`, `random_player_error`, `candidate_rate_error`, ...
- **Fix:** `add_collection_flags(parser, *, directed_forks=mode)` and `collection_caps(args) ->
  CollectionCaps`, raising one `ValueError` that names the flag.
- **Example:** `collection_flags`, `0a5821fc1`.
- **Watch out:** folding checks changes which error wins when two fail; a check that runs a JVM
  is stubbed at its owning module.
- **Example:** `add_worker_stop_flags(parser, *, only_with)`, with the config fields made by
  `stop_timeout_field()` and `recycle_seconds_field()`, `fa235350c`.

## 12. Composition root package

- **Symptom:** tests import `run_build_decks`, `_parse_label`; CLI modules form a flat set that
  every test reaches into.
- **Fix:** `command_line` exporting `main(argv=None)` and `build_parser`; big commands become
  private subpackages exposing `add_parser` to their parent; tests go through
  `build_parser().parse_args(argv).func(args)`.
- **Example:** `98356eeb1`.
- **Example:** `price_predictor.infrastructure.command_line`, `4b627cde5`.
- **Example:** `draft.infrastructure.command_line`, `c9902f2b2`.

## 13. Merge adapters that drive the same thing

- **Symptom:** two connectors launch the same worker JVM with overlapping setup.
- **Fix:** one connector with one method per job (`PlaytestConnector.generate_pools`).
- **Example:** `forge_workers`, `0a17203fa`.

## 14. Delete surface only tests use

- **Symptom:** constructor parameters, config fields or methods with no caller in `src/` or
  `scripts/` (`tree=`, `script_file()`, `EncodeCardsConfig` paths nothing reads once a package
  owns them).
- **Fix:** delete them and the tests that pin them.
- **Example:** `c8467fa94`, `f19dea4cb`.
- **Example:** `TrainEncoderConfig.validation_fraction`, which no command set, `fd450f468`;
  `MatchOutcomeSupervisor._count_output_lines`, `1d1dd604a`.
- **Watch out:** a config that a checkpoint records (`asdict(config)`) keeps its fields.
- **Example:** four of `PoolOptions`' fields were set by tests only; they are class constants a test
  patches, `790e163c6`.

## 15. Drop pass-through re-exports

- **Symptom:** a package re-exports a name it does not own (`BASIC_LAND_NAMES`,
  `count_complete_lines_and_truncate_partial`).
- **Fix:** callers import from the owner; the re-export goes.
- **Example:** `COLOR_ORDER = WUBRG`, a second name for another package's tuple, `21140ba18`.

## 16. Give the method instead of the attribute

- **Symptom:** a caller reads `obj._private` (`locator._cards_path`). The import boundary test
  cannot see attribute access, so grep for `\._[a-z]` on the package's objects.
- **Fix:** give the caller what it needed as a method or property, or move its work inside.

## 17. One general-purpose entry instead of twins

- **Symptom:** parallel names per kind with the same shape: `load_scorer_checkpoint` /
  `load_picker_checkpoint`, `ScorerRunFiles` / `PickerRunFiles`, `ScorerSnapshot` /
  `PickerSnapshot`.
- **Fix:** one entry point for every kind, the kind given by the model class the caller passes:
  `load_training_checkpoint(path, model_cls: type[M]) -> TrainingCheckpoint[M]` (a `Generic`),
  so the static type is kept and a file of the wrong kind is refused with a message. A private
  table per kind holds what differs (config class, metric key, file names). Keep separate names
  where many callers want the plainest call (`load_scorer(path, device)`, 13 call sites).
- **Watch out:** "somewhat general-purpose" (Ousterhout): fold kinds that share a shape, not
  everything into one dispatcher.
- **Example:** the build-decks and pick-decks use cases differed only in how 23 cards are chosen;
  `generate_decks(builder, pools, writer)` runs both, `94dfbbe4d`.

## 18. Un-export what callers neither build nor read

- **Symptom:** an exported class whose members no caller reads: an argument bag filled once
  inline (`ScorerSnapshot(...)`, `WorkerRecords(...)` inside `WorkerLaunch(...)`), or an object
  that only passes through.
- **Fix:** an argument bag goes (pattern 19, keyword arguments, or flat fields on the object that
  travels); a pass-through object's type stays private.
- **Example:** `WorkerRecords`, `WorkerStopProtocol` flattened into `WorkerLaunch`, `1ca460199`;
  the snapshots, `84e94528a`. Flattening a bag into fields of the object that travels moves its
  members rather than removing them: `--members` counts dataclass fields (25 → 22, not 25 → 13).
- **Watch out:** a returned object whose members callers read is interface whether or not its
  class is exported. Hiding its name changes the count, not what callers know: shrink its
  members instead, and keep the name exported when callers store it in typed fields
  (`TrainingBatch`, `EmbeddingTable`). `interface_report.py --members` lists the members;
  `--by-caller` shows where each name is used.

## 19. Fix at construction what is fixed for the lifetime

- **Symptom:** every call passes the same objects: `save(snapshot)` where the snapshot carries the
  same model, optimizer and directory each epoch.
- **Fix:** take them once in the constructor (`RunCheckpoints(config, model, optimizer,
  card_encoder=None)`), and let each call pass only what changes (`.save(epoch, best, *,
  new_best)`). The argument-bag type disappears. Count the constructor against CodeScene's
  four-argument limit: take the config object that already holds the directory rather than the
  directory plus its siblings.
- **Watch out:** check the new class name is not taken elsewhere in the package's layer.
- **Example:** `WinnabilityLabelTable.from_games(rows, cards, shrinkage_k)`: labels and weights
  were given the same `shrinkage_k` at two call sites, `fd450f468`.

## 20. Stateless class with one method → a function or a method of its argument

- **Symptom:** `MatchWorkerConnector().start(launch)`, `SealedEncoderStore().save_encoder(...)`:
  callers build an object with no state only to call one method.
- **Fix:** a module-level function, or a method on the object it takes (`launch.start()`).
- **Example:** `WorkerLaunch.start()`, `1ca460199`; `save_sealed_encoder`, `6be99ee53`.
- **Watch out:** tests that swapped the instance (`supervisor._connector = Fake()`) lose that
  seam: patch the method on the class through one shared fixture (`worker_starts` in
  `tests/unit/conftest.py`).
- **Not a `@staticmethod`.** Java needs a class to hold a function; in Python the module is that
  namespace, so a class holding stateless functions adds a second name for nothing. Moving the
  method to `@staticmethod` keeps the class. The Google Python style guide forbids it outside an
  API that requires it, and Jack Diederich's "Stop Writing Classes" (PyCon 2012) makes the same
  case. A `@staticmethod` is acceptable only when a subclass overrides it or a framework looks it
  up on the class.
- **A `@classmethod` alternative constructor is fine:** a class method that returns an instance of
  its own class (`CollectionCaps.from_args(args)`, like `dict.fromkeys` or
  `datetime.fromtimestamp`) belongs to the class it builds.
- **Example:** `TrainScorerUseCase().execute(config)` → `train_scorer(config)`, and the other five
  use-case classes, `0cc32709d`, `94dfbbe4d`, `c8fe9f845`, `46f1dbb41`, `07f32617c`.
- **Watch out:** a package and its function may share a name (`train_scorer.train_scorer`).
  `import pkg.train_scorer as module` still gives the package; patch the function by its dotted
  string.

## 21. Derive a list written twice

- **Symptom:** each caller writes two lists that must agree, one a subset of the other (the
  resumable path flags, and the same flags minus one as the manifest's inputs).
- **Fix:** the owner derives the second from the first (`ResumableFlags.input_paths(args)`).
- **Example:** `aabf212fd`. Before removing a helper, list every value callers read through it:
  draft read its recorded run directory through the removed `resumed_input_paths`, which needed
  `.checkpoint_dir(args)`.
- **Example:** twelve `DEFAULT_*` constants restated a dataclass's field defaults to its readers,
  which read `CollectionCaps()` instead, `867badad4`. A file's header was a tuple in its writer
  and another in its reader's package, kept equal by a test: `winnability_label_file`, `93466aa34`.
- **Example:** `[MASK]`, `[PAD]`, `[UNK]` and `cardname` were spelled again by the vocabulary builder and
  by the encoder's mask draw, which read `vocab.txt` a second time for their ids: `MtgTokenizer.MASK`
  and `id_of`, `144560e27`.

## 22. Return the shape, not files in an order

- **Symptom:** one layer writes rows in an order (`k // n` against `k % n`), another names the
  files, a third decodes the position back into a pair and infers `n` as a square root.
- **Fix:** the package that drives the workers takes the structure and gives it back:
  `lay_out_round_robin(work_dir, (a_decks, b_decks), workers)`, then `play_round_robin(...) ->
  outcome[a][b]`. The aggregate is a pure function of the grid.
- **Example:** `forge_workers`, `c8fe9f845`. The same module then had one place to clear an old
  run's files (bug `976241ca1`).
- **Watch out:** a missing tail (an empty shard) must still give a row per A deck.

## 23. Resume from what the file says

- **Symptom:** a resumed run skips as many inputs as the output has lines, while some inputs
  write no line.
- **Fix:** match the kept rows against the inputs by content, and refuse a file whose rows do not
  come from these inputs in order.
- **Example:** `generate_decks`, bug `20cecd270`.

## 24. Name the input instead of guessing it beside another

- **Symptom:** the code reads `flag_path.parent / "vocab.txt"`, and nothing writes a file there.
- **Fix:** a flag names the file, the run records it, and a resumed run inherits it. No fallback to
  the guess.
- **Example:** `train-scorer --vocab-path`, bug `8bc365347`.

## 25. A layer that only forwards goes

- **Symptom:** an application module makes a directory and calls one connector method.
- **Fix:** the connector makes its own directory and the command calls it.
- **Example:** `application/generate_pools.py`, `b3aefebde`.

## 26. Group for the map, keep the main module's import path

- **Symptom:** a flat folder whose file names do not say what each is part of
  (`deck_search_moves.py`, `manabase.py`, `encoder_model.py`).
- **Fix:** one package per concept, named by the glossary and, where one module is the concept,
  named like that module: `domain/deck.py` → `domain/deck/_deck.py` leaves every
  `from sealed.domain.deck import ...` as it was. An application package takes its command's name.
  The folder's `__init__.py` and the module's `CLAUDE.md` list the entries with one sentence each.
- **Example:** `c662e0898`, `199939302`, `b60b8605b`, `2a25a3df5`, `6389cf17d`.
- **Watch out:** grouping alone hides little. Count what each package hides, and keep torch out of a
  package a torch-free caller imports.
- **Example:** three trainers under `draft/application/train_draft_agent/`, one subpackage per command,
  with `_examples` and `_schedule`, which only they share, private to the folder, `d3e7b2960`,
  `61dc9fb4d`. The parent re-exports nothing, so importing one trainer loads no other; `BoundedFolder`
  holds both rules (`subfolders`, `shared`).

## 27. Shared code leaves the package it piled up in

- **Symptom:** a package named after one subject is imported for others, because it is the one every
  package may import: `price_predictor.infrastructure` held the Forge JVMs, the run manifest and the
  card format, and few of its outside importers wanted a price.
- **Fix:** a top-level package per subject, below every package that uses it; a module only one
  consumer's concepts explain moves to that consumer. Moves come first, import-only, one package per
  commit; interfaces narrow afterwards.
- **Example:** `f3655646c`, `b6f85f082`, `10c2748a5`, `ca6740c1b`, `422d1cfe0`; to `sealed`,
  `e69b903c7`, `0fe3ae521`.
- **Watch out:** old pickles naming a moved class stop loading, which is accepted. Patches that replace a
  dangerous call by its dotted name (the process kill) must move in the same commit, and their guard
  test runs before any other. Code a running process imports late breaks when the move is merged.

## 28. A stream object for the second driver

- **Symptom:** a use case builds another one's class with a config half filled with dummies, then calls its
  private methods to get the loop without the command around it.
- **Fix:** the loop becomes an object of its own that yields results (`LiveDrafts(...).records()`); the
  command that appends them to a file and the trainer that learns from them are two plain consumers.
- **Example:** `draft.application.generate_draft_data`, `4417ccb9b`.
- **Watch out:** closing the generator must stop the worker: test a consumer that stops early, one that
  raises, and an interrupt.

## Anti-patterns (rejected)

`Seen` counts how often a pass proposed it before it was rejected.

| Anti-pattern | Seen | Where |
|---|---|---|
| Moving a type to `domain` to cut the name count when it holds paths, run ids or other adapter settings | 1 | `WorkerLaunch` and friends stayed in `forge_workers` |
| Folding a field into a pinned type (a Java twin, a manifest, a one-to-one field test): keep a separate public name | 1 | `directed_fork_needs` beside `CollectionCaps` |
| A facade over adapters with the same knowledge: fewer names, nothing hidden | 1 | `ForgeWorkers` over three connectors |
| Moving training logic into infrastructure to shrink an interface | 1 | the train/validation split stays in application |
| A one-consumer abstraction | 1 | a full `ScorerDataset` |
| Hiding knowledge by adding names without folding them back (see 17–19) | 1 | the first `checkpoints` redesign, 6 → 12 names |
| Grouping by kind of class: the deck, scorer, search and picker in one domain package | 2 | it would load torch for `effects`' manabase and export ten names from one `__init__`; draft: `loaders/`, `losses/`, `loops/`, where no entry says how an agent is trained |
| A new exported class where methods on an exported one hide the same | 1 | `RoundRobin` beside `PlaytestConnector`: 5 names and 26 members, against 4 and 23 with two connector methods |
| A new argument bag in a redesign (see 18) | 2 | `GeneratedDecksRun(pools_path, output, label, resume)`: `generate_decks` takes the existing `GeneratedDecksWriter` instead; draft: `SavePoint` and `PodSetup`, a copy of `DraftWorkerLaunch` |
| An object that acts and then judges its own traces | 1 | a worker pool that scans its own logs for the verdict: `WorkerLogs` stays beside it, as `effects` keeps one report over many pools |
| A generic launcher that takes one worker's protocol as a parameter | 1 | `stop_properties` on `WorkerLaunch` |
| One protocol over two objects whose inputs differ | 1 | a `PriceModel` over a `Card` and over text with printing data |
| `domain`/`application`/`infrastructure` in a package with no domain | 1 | `forge_runner` and `run_files` hold their entries directly |
| A shared helper kept in the first trainer's module, imported by the others as a private name | 1 | draft: `_select_device`, `_check_dims`, `_PlateauLR` |
| A loop merged across message texts: a protocol of six methods around 60 lines | 1 | draft: one `OfflineRun` for the imitation and the RL loops, which differ in their messages, step log and train mode |
| An infrastructure entry formatting through the application | 1 | draft: `draft_worker` writing the agent mix with an application function; `agent_mix` is a domain entry both import |
| Names or folders by generation number | 1 | draft: `gen1/`, `gen2/`, `gen3/`: a number names a run, and one trainer trains several |
| A package named for a mechanism, whose sentence needs "and" | 1 | draft: `agent_training/` for all the trainers share, beside `train_draft_agent/` |
