# Registry of deepening patterns

Leaks found in this repo's deep-module passes, and the interface shape that hid them. Use it in
step 3 of the skill: for each exported name, read how callers use it, match the symptom here, and
apply the fix shape. After a pass, add each new pattern (or a new example of an old one) with its
commit, and update the `Seen` counts in the index. Passes so far: `sealed.infrastructure`
(2026-12-21/22), `sealed.application` and `sealed.domain` (2026-12-22).

Each entry: **symptom** (what callers do that gives the leak away), **fix** (the interface that
hides it), **example** (package, commit), **watch out**.

## Index

`Seen` counts the distinct leaks of this kind found so far, over all passes; copies of one leak
in several callers count once. `Where` lists them by package. After each pass, raise the counts
and extend `Where` (or add a row); a pattern seen often is worth checking first in the next pass.

| # | Pattern | Symptom in one line | Seen | Where |
|---|---|---|---|---|
| 1 | Built object instead of payload | Callers rebuild objects from what a loader returns | 3 | checkpoints: scorer, picker, card encoder |
| 2 | Typed value object, converted at the edge | A mapping of wire names crosses the boundary and is parsed back | 1 | forge_workers: collection caps |
| 3 | Slot object instead of path pairs | Callers receive paths and do `exists()`/read/write themselves | 1 | card_files: embedding slots |
| 4 | Owner keeps its defaults | Several callers compute the same `x or y` fallback | 2 | card_files: embeddings beside the cards; command_line: `encode-cards` manifest directory |
| 5 | Writer object owns the format and resume | The package returns a formatted line; callers own open mode, newline, resume | 1 | corpus_files: generated decks |
| 6 | One format, one writer, one reader | Another package writes the same file format by hand | 1 | corpus_files: effects coverage decks |
| 7 | One-call resolver for a repeated call sequence | Several callers repeat the same 4–5 calls in the same order | 3 | trainer_resume; application: deck building; winnability labels in three scripts |
| 8 | Writer beside its reader | The code writing a record lives in another layer than the code reading it | 2 | trainer_resume: training_config; forge_workers: the playtest round robin |
| 9 | Run-files object owns names and save order | Callers name checkpoint files and decide what is saved first | 3 | checkpoints: scorer, picker; the scorer's file names (`84e94528a`) |
| 10 | Shared helper with the variance left outside | The same algorithm is copied across packages with small differences | 2 | card_files: embedding table; draft: missing-cards sample |
| 11 | Flag group: register + validate into a value object | Callers add flags one by one and run several `*_error(args)` checks | 1 | collection_flags |
| 12 | Composition root package | Tests import `run_*` and `_parse_*` from CLI modules | 1 | command_line |
| 13 | Merge adapters that drive the same thing | Two connectors launch the same worker | 1 | forge_workers: pool + playtest |
| 14 | Delete surface only tests use | Parameters, fields or methods with no production caller | 5 | card_files: locator `tree=`/`script_file()`; `EncodeCardsConfig` paths; application: `validation_fraction`, `_count_output_lines`; forge_workers: playtest timeouts |
| 15 | Drop pass-through re-exports | A package re-exports another package's name | 3 | `BASIC_LAND_NAMES`; `count_complete_lines_and_truncate_partial`; domain: `COLOR_ORDER` for `WUBRG` |
| 16 | Give the method instead of the attribute | A caller reads `obj._private` | 2 | card_files: `_cards_path`; application: a script calling two use cases' private methods |
| 17 | One general-purpose entry instead of twins | One exported name per kind (scorer, picker) for the same shape | 2 | checkpoints (`cb66be430`, `84e94528a`); application: search and picker behind one `Builder` |
| 18 | Un-export what callers neither build nor read | An exported type callers only name in a hint, or fill once as an argument bag | 5 | checkpoints: `*Snapshot`; forge_workers: `WorkerRecords`, `WorkerStopProtocol`; application: the results of `train-scorer`, `train-picker` and `encode-cards` |
| 19 | Fix at construction what is fixed for the lifetime | Every call passes the same model, optimizer, directory | 4 | checkpoints: snapshots per save; trainer_resume: `load` per call; application: `Builder`, `WinnabilityLabelTable` |
| 20 | Stateless class with one method → a function or a method of its argument | Callers build an object only to call one method on it | 8 | forge_workers: `MatchWorkerConnector`; checkpoints: `SealedEncoderStore`; application: the use-case classes |
| 21 | Derive a list written twice | Two lists in each caller that must agree (one a subset of the other) | 3 | trainer_resume: resumable paths and manifest inputs; domain: cap defaults; price_predictor: the label file's columns |
| 22 | Return the shape, not files in an order | A convention about line order or file names is known in several layers | 1 | forge_workers: the playtest round robin |
| 23 | Resume from what the file says | A resumed run skips as many inputs as there are lines | 1 | application: `generate_decks` |
| 24 | Name the input instead of guessing it beside another | A file is looked for next to the file a flag names | 1 | application: Phase B's vocabulary |
| 25 | A layer that only forwards goes | A module calls one method of the layer below and nothing else | 1 | application: `generate_pools.py` |
| 26 | Group for the map, keep the main module's import path | A flat folder whose names do not say what each file is part of | 1 | domain: `deck`, `match`, `deck_search`, `card_encoder`, `collection_settings` |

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
  half the job; fold the names back with patterns 17–19. Payload keys stay byte-identical and old
  checkpoints must load: characterise with real old files.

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

## 8. Writer beside its reader

- **Symptom:** the record format's reader is in one package, its writer (`_build_training_config`)
  copied in each application module.
- **Fix:** move the writer next to the reader (`recorded_config(config)` in `trainer_resume`), so one
  module owns the format.
- **Example:** `aa8619be6` (three copies gone).
- **Example:** the playtest wrote its matches files in `application`, and `domain` read their
  outcomes; both are `forge_workers/_round_robin.py`, `c8fe9f845`.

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

## 11. Flag group: register + validate into a value object

- **Symptom:** callers call `add_cap_flags`, `add_directed_fork_flags`, `rule_list`, then
  `caps_from_args`, `random_player_error`, `candidate_rate_error`, ...
- **Fix:** `add_collection_flags(parser, *, directed_forks=mode)` and `collection_caps(args) ->
  CollectionCaps`, raising one `ValueError` that names the flag.
- **Example:** `collection_flags`, `0a5821fc1`.
- **Watch out:** folding checks changes which error wins when two fail; a check that runs a JVM
  is stubbed at its owning module.

## 12. Composition root package

- **Symptom:** tests import `run_build_decks`, `_parse_label`; CLI modules form a flat set that
  every test reaches into.
- **Fix:** `command_line` exporting `main(argv=None)` and `build_parser`; big commands become
  private subpackages exposing `add_parser` to their parent; tests go through
  `build_parser().parse_args(argv).func(args)`.
- **Example:** `98356eeb1`.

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
| Grouping by kind of class: the deck, scorer, search and picker in one domain package | 1 | it would load torch for `effects`' manabase and export ten names from one `__init__` |
| A new exported class where methods on an exported one hide the same | 1 | `RoundRobin` beside `PlaytestConnector`: 5 names and 26 members, against 4 and 23 with two connector methods |
| A new argument bag in a redesign (see 18) | 1 | `GeneratedDecksRun(pools_path, output, label, resume)`: `generate_decks` takes the existing `GeneratedDecksWriter` instead |
