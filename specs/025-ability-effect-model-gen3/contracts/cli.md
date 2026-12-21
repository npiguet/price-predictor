# Contract: CLI surface (delta)

**Feature**: `025-ability-effect-model-gen3`
Authority: [`../../2026-10-30-ability-effect-model-gen3.md`](../../2026-10-30-ability-effect-model-gen3.md) § 15.
Base: [`../../024-ability-effect-model-gen2/contracts/cli.md`](../../024-ability-effect-model-gen2/contracts/cli.md).

Only flags and behaviour this feature adds, removes or changes. Defaults are contract. Every refusal
happens before any game, training step or file write, exits 1 and names what failed; the reason is also written to the command's `run.json` outcome. Only an argparse usage error (a missing required flag, a value outside its range) exits 2.

No `effects`, `sealed` or `draft` flag names a default path under `output/` or `models/` for a file the command writes or a checkpoint it reads: each is required (artifact-layout rule 2). The converted card trees are the one default, `--cards-folder`, the gen-3 `output/effects/gen3/converted/cardsfolder` and `tokenscripts`. The `price_predictor` commands keep their older defaults (`src/price_predictor/CLAUDE.md`). `run.json` lists each path the command reads, those it takes from a corpus manifest or a checkpoint (or, on a `--resume`, from the resumed checkpoint) included.

## `python scripts/rules_catalogue.py validate` (existing)

No new flag. Also fails on:

- a scenario with neither a `detector` declaration nor `{"none": reason}`;
- an unknown detector family, or parameters the family does not declare;
- a declaration whose `record_kind` differs from the scenario's, a family parameter naming a card
  (a `selector` such as `Card.namedX`), or a `failed_check` declaration whose `check` is not a
  `PlayabilityCheck` value;
- a non-base scenario variant with neither `operation` (one of the ten) nor `{"unclassifiable": reason}`;
- an `operation` on the base variant (the first one), or a base variant whose `delta` is not empty;
- a `departure` outside its enums, or `resolution` without `status = confirmed`.

The enums are imported from `effects.domain.rule_catalogue`.

## `python scripts/rules_catalogue.py gen3-fields` (existing)

No new flag (a hidden `--rules-dir` for tests). First checks that every rule only `turn_action`
records show reads `recorded`, and exits 1 writing nothing otherwise. Then recomputes
`learnable_after_gen3` after a map rerun, prints the rules `NEWLY LEARNABLE` and `NO LONGER LEARNABLE`
against the `learnable` member of `rules/gen3-fields.json`, and rewrites that member; a first run
records the baseline.

## `python scripts/rules_catalogue.py directed-rules` (new)

| Flag | Default | Meaning |
|---|---|---|
| `--counts PATH` | required | gen-2's per-rule counts, as `rule-counts` writes them |
| `--probabilities-output FILE` | none | also write each listed rule's records per registered polarity here, the file `match-outcomes` computes its directed-fork probabilities from (below); nothing is written without it |
| `--count-per-polarity N` | 100 | the records each polarity (`fires`, `does_not_fire`) of a rule needs; written into the file as `count_per_polarity` |
| `--cards-folder DIR` | `output/cardsfolder` | the converted tree whose card names the wording list uses |
| `--forge-editions-path DIR` | `../forge/forge-gui/res/editions/` | Forge's editions: a card no sealed pool deals (every listing an `Online`, `Funny` or `Other` edition's or a `[rebalanced]` section's, `Promo` editions not judged, or a name starting `A-`) leaves the wording list |
| `--forge-cards-path DIR` | `../forge/forge-gui/res/cardsfolder/` | Forge's card scripts: a card whose script uses the `MakeCard` API anywhere is excluded as the editions' cards are; a missing folder or one holding no script exits 1; listed among the run manifest's inputs |

Writes `rules/directed-fork-rules.txt` (FR-014b: the rules of `ALWAYS_DIRECTED`, 704.5f and 702.98a,
each printed with its reason, and every rule with fewer than 100 `fires`
records or no `does_not_fire` record that has a forkable scenario variant; a rule the counts omit counts as
zero when one of its scenarios declares a detector that tags gen-2 records; never a rule of
`NOT_DIRECTED`, which FR-014b lists, each printed with its reason) and
`rules/coverage-wording-cards.txt` (FR-038a: every card those rules' scenarios name, a back face or
meld result under its front card's converted name, less the cards no sealed pool deals), and `rules/directed-fork-counts.json`: the
members of `--counts` the list is decided from (`rules`, and the rule ids of `not_countable` and
`none`), one rule a line, so the list regenerates from checked-in files alone. Prints, per rule, its
forkable scenario variants, those of the polarity its counts lack first and starred.
Being listed does not set a rule's probability: it follows the rule's counts (`--probabilities-output`, below).

`--probabilities-output FILE` writes, for `match-outcomes --directed-fork-probabilities`, a JSON
object holding `--count-per-polarity` and, in list order, each listed rule's record totals on the
polarities its registered scenario variants have (`rules/directed-fork-scenario-variants.tsv`; the
polarities `fires` and `does_not_fire` of `effects.domain.directed_polarities.forkable_polarities`, as
the collector takes them):
`{"count_per_polarity": 100, "rules": {"121.2": {"fires": 0}, "702.9a": {"does_not_fire": 40}}}`. A
rule the counts cannot speak for has 0 records on each of its polarities; a rule whose registered scenario variants
are all polarity `other` gets no entry, so `match-outcomes` gives it `--directed-fork-probability`.
Only registered rules are listed, so `directed-fork-rules.txt` and the file agree with
`match-outcomes`' reader. A rule's probability is
`price_predictor.domain.directed_fork_probabilities.directed_fork_probability` over its polarities'
records and the count: 0 when every polarity has reached the count, 1 when a polarity has none, else
the larger of 0.05 and the share of the count the shorter polarity still misses.

## `python -m effects rule-counts` (new)

| Flag | Default | Meaning |
|---|---|---|
| `--records-dir DIR` | required | shards to count; gen-2 or gen-3, not mixed |
| `--output PATH` | required | counts file, inside an `inputs` run |
| `--cards-folder DIR` | `output/effects/gen3/converted/cardsfolder` and `tokenscripts` | sidecars the detectors read; repeatable, as `build-corpus` |
| `--altered-card-scripts DIR` | required | altered-card sidecars; an empty value reads none |
| `--rules-dir DIR` | `rules` | scenarios and their detector declarations |
| `--workers N` | 12, as `build-corpus` | parallel shard readers, 1 to 12 (exit 2, usage); never the CPU count |

Prints one line per rule, grouped by unit: `fires` and `does_not_fire` counts, each split
`random_player / forge_ai / aimed / fork`; then the rules declared `none` with their reasons, the rules not
countable on the records' generation, and the size of the review list; before them the rules
declared with zero records, the untaggable scenarios with their reasons and the `same_as` scenarios
with what they are counted under. The counts file lists a rule no record tags under
`declared_zero`, beside `untaggable` and `same_as`, and also holds `generation` (`gen-2` or `gen-3`, the records' generation)
and `carriers`: per rule, the script files of the cards whose lines are its tags' condition
entities, each with the line keys its tags act through and its record count, read by the steered
altered-card round (FR-058f), as `rule -> [{script_file, records, lines: [{key, records}]}]`, a key
spelled as a sidecar spells it (without `script_file`). A gen-3 game whose shard holds no
game-end marker (a cut game, which `build-corpus` drops) counts toward no rule, review entry,
carrier or `not_countable` rule, and its records are read but not in `records`, as in the
build's `rule_counts`; the file's `cut_games` and a printed line say how many games were left
out. The steered altered-card round's own count of its shards prints the same line. Exit 1 when the directory holds no shard, holds a
gen-1 shard, or mixes generations.

## `python -m effects validate-corpus` (existing)

Flags this feature adds (each of `Thresholds`, `effects.application.corpus_validation.findings`):

```
--min-presence-records N        1000   gen-3 records a window needs before a kind every game
                                       writes that it lacks fails the run
--min-trigger-fired-share F     0.05   share of the trigger records of games that ended in the
                                       window that must report fired=true
--min-cost-evidence N           200    see below
--altered-card-scripts DIR           required; an empty value reads none
                                       the perturbed-script tree whose keys a collect-altered-cards
                                       corpus names
--min-outcome-evidence N        20     linked effect halves a window needs before one carrying
                                       no outcome fails the outcome check
--min-duplicate-kind-records N  20     records of one kind a window needs before that kind's
                                       repeat share is judged by --max-duplicate-rate
--max-unit-event-repeat-rate F  unset  share of card_drawn, card_milled and card_discarded
                                       events that may repeat another in the same record;
                                       unset, watched
--max-unfound-mirror-rate F     unset  share of fork records whose mirror is nowhere in a
                                       directory read whole; unset, reported without failing
--max-unmarked-closed-game-rate F  unset  share of the games a later game of their JVM
                                       lifetime follows that may lack a game-end marker;
                                       unset, watched
```

Behaviour:

- `--min-cost-evidence` sets two thresholds: the activation records needed before one cost channel
  never populated fails "cost fields are not all empty" (under it, watched), and the gen-3 cost
  halves needed before none of them meeting its effect half fails the cost-half pairing check.
- Kind presence (`KindPresence`) judges a window of at least `--min-presence-records` gen-3
  records: cost and effect halves, trigger, combat, the three playability subkinds and the draw
  step's turn action; the decision subkind only when the run's `run.json` records a
  `playability_rate` above 0 (the smallest any invocation recorded). Rarer kinds are watched.
- The positives floor reads the trigger records of games that ended in the window: a gen-3 game
  has ended when its game-end marker is read, an older game when one of its records holds
  `player_won` or `player_lost`. Under 50 such records it is watched.
- The gen-3 games without a game-end marker are watched, by count and share (a game still running
  at the window's end has none); the check fails only when no game of the window wrote a marker
  while one of them is followed by a later game of its JVM lifetime. The records the markers say
  the cap withheld are summed, watched. A marker owes `records_withheld`.
- A keyword key in an altered-card tree the run was not given fails the keyword-join check as
  unchecked; a machine with no converted tree at all watches it.
- A copy keying its keyword lines into the copied card's file is watched.
- The outcome check judges effect halves: it fails when a window holds `--min-outcome-evidence`
  halves with a `link_id` and any of them carries no outcome, or when the outcomes take one value;
  a half without a `link_id` (a mana or rescue record) may carry none. The share of halves with a
  null outcome is printed.
- The mirror check compares a fork's turn with its mirror's. A mirror no record carries fails the
  check over a directory read whole (a `--limit` the directory ends before included) and is judged
  by `--max-unfound-mirror-rate` when given; when `--limit` stopped the read the forks are counted
  apart, not judged, and a window comparing none is watched, never passed.
- The repeat-event check judges the types other than `card_drawn`, `card_milled` and
  `card_discarded` by `--max-duplicate-event-rate`; those three, written one event per unit, are
  counted apart. A `life_change` is judged with the rest (lifelink gains once per source).
- The fork attribution share reads the events a fork record lists or buffers, not a trigger's
  firing event or a rewrite's `incoming` and `outgoing`, which name no clause by design.

Exit codes:

| Code | When |
|------|------|
| 0 | every invariant holds |
| 1 | an invariant breaks, including "every shard line decodes": a line that does not decode is that finding, naming shard and line (logged at ERROR); the shard's records before it are measured and the other shards read on |
| 1 | no shard under `--effect-records`, or a record whose `generation` the reader does not accept (`UnacceptedGenerationError`) |

Every invariant prints the number it measured, passed or not.

## `python -m sealed match-outcomes` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--playability-rate P` | 0.01 (was 0.1) | stage 1 of decision sampling (FR-033b): the share of enumerated decision candidates evaluated; a dropped one is not evaluated for the record |
| `--zone-candidate-rate R` | 0.0001 | share of zone-bucket candidates written, both stages together |
| `--plain-candidate-rate R` | 0.001 | share of plain-bucket candidates written, both stages together |
| `--count-dropped-events` | off | count events arriving with no open record, by event type and engine phase; a kept protection or directed fork's and a written forced resolution's under the phase prefixed with its kind (`protection:main1`, `directed:`, `intervention:`); a probe files every event it hears, so it has no count; print at the end |
| `--max-records-per-game N` | 5000 | records one game may write, its forks' included; past it the worker withholds the rest, counts them and prints one line naming the game, the turn and the acting card of the most frequent withheld record (FR-041a); below 1 is refused |
| `--directed-fork-rules LIST` | none | comma-separated rule ids |
| `--directed-forks-per-game N` | 2 | directed-fork budget per game, beside the existing fork budgets |
| `--directed-fork-probability P` | 0.25 | chance a matching boundary forks; must be in (0, 1] |
| `--directed-fork-probabilities FILE` | none | each listed rule's records on its registered polarity and the count a polarity needs (`rules_catalogue.py directed-rules --probabilities-output` writes it, § `python scripts/rules_catalogue.py directed-rules`); the rule's own probability, recomputed during the run (below); a listed rule without an entry takes `--directed-fork-probability`, one at 0 is never forked |
| `--outcomes-dir DIR` | `--effect-records DIR` when given, else none: one of the two is required (exit 2, `outcomes_dir_error`) | the directory `match-outcomes.txt` and `cards-played.txt` are appended to |
| `--cards-folder DIR` | none | the converted card tree the records' keys join against (§ The conversion a collection joins against); required with `--effect-records` and refused without it, exit 2 |

Before any worker starts, exit 2 naming the rule when a listed rule:

- has no detector declaration, or a declaration `none`;
- has no non-base scenario variant classified into an operation;
- is not registered in `forge-connector` (checked by one run of `DirectedRulesMain`).

`--directed-fork-probability` outside (0, 1] exits 2. A `--directed-fork-probabilities` file that is missing, not `{"count_per_polarity": N, "rules": {rule: {polarity: records}}}` (the older flat map from rule to probability among them), names a rule not in `--directed-fork-rules`, or gives a rule two polarities exits 2 naming the file and the rule: the workers' tally counts a rule's kept forks, not each polarity's. With `--effect-records`, the supervisor computes each rule's probability from the file at start, and again at every status line's log scan with the forks the rule's tally lines report `kept` added to its polarity's records; each worker spawned after a scan receives that scan's `effect.directed.probability.<rule>`, and a running worker keeps the value it started with. The flags ride the cap properties
`effect.directed.fork.rules`, `effect.directed.forks.per.game`, `effect.directed.fork.probability`, `effect.directed.probability.<rule>` (one per file entry),
`effect.count.dropped.events`, `effect.max.records.per.game`.

A listed rule's own probability rides `effect.directed.probability.<rule>`, the rule id as
`effect.directed.fork.rules` lists it (`-Deffect.directed.probability.704.5f=1`): a number in
[0, 1]; a rule at 0 never forks; a rule without the property forks with
`effect.directed.fork.probability`; a property naming a rule the list does not hold is not read.
A value that is not a number in [0, 1] (`NaN` and `Infinity` included) ends the worker before
Forge is initialised with exit 2 and `Error: -Deffect.directed.probability.<rule> must be in [0, 1], got: <value>`
(`must be a number, got: <value>` when it does not parse). The worker's startup line names them:
`Directed forks: <rules>, up to <n> per game, probability <p>[, by rule {<rule>=<p>, …}]`.
At a boundary the rules are considered in descending order of probability, ties in list order
(`src/effects/docs/forks.md` § Directed forks).

The three sampling rates ride `effect.playability.rate`, `effect.zone.candidate.rate` and
`effect.plain.candidate.rate`, and are shared with `collect-coverage` and `collect-altered-cards` through
the common cap flags (`add_cap_flags`; Python `CollectionCaps.zone_candidate_rate`,
`plain_candidate_rate`). A rate outside [0, 1], or a candidate rate above `--playability-rate`, is
refused before any game, as the random-player flags are (`candidate_rate_error`): exit 2 on
`match-outcomes`, 1 on the `effects` collectors. A special candidate (FR-033b) is written whenever
stage 1 keeps it. Every collecting run of a corpus, the held-out coverage round included, uses
the same three rates (FR-059a).

`--workers N` is 1 to 12 (exit 2, usage). With `--effect-records DIR`, `DIR` is the run directory:
the shards at its top level, every worker log under `DIR/logs/` (`<run id>.<slot>.log`, never
beside the shards), each worker's stop file beside its log and the run's progress file
(`logs/<run id>.progress.txt`, a line per match played to its end, random-player matches
included). The workers honour the stop protocol (§ Match worker stop protocol, with
`--stop-timeout` and `--recycle-seconds`, both refused without `--effect-records`, exit 2; the
workers' engine is judged there too, `--allow-degraded` refused without `--effect-records`, exit 2). At
every status line and at the end the supervisor scans what the logs gained for failure lines
(`price_predictor.domain.worker_failures`, as on the collectors) and prints them by kind; at the
end it prints the run's totals, the hook-failure counts, the fork refusals and how the workers
ended, and records in
its `run.json` entry, at start, the resolved `caps` (the collectors' members, so the three rates of every run can be compared), and at the end `run_id`, `matches` (outcome rows), `matches_played` (progress lines),
`worker_failures`, `worker_failure_examples`, `hook_failures`, `fork_refusals`, `directed_fork_tally`, `worker_survivors`,
`worker_stops`, `worker_engine`, `conversion`, `collection_version`, `stop_timeout`, `recycle_seconds`, `match_outcomes` (the outcome file's path) and `final_directed_rule_probabilities` (each listed rule's probability as last recomputed; the caps' `directed_rule_probabilities` when the run was given no `--directed-fork-probabilities`). A run that played matches (outcome rows, progress lines or
random-player match errors, so a run of random-player matches alone counts) and wrote no effect
record exits 1. `match-outcomes.txt` and `cards-played.txt` go to `--outcomes-dir`, which defaults
to `DIR`: a collection writes nothing outside its run directory. Their format and content do not
depend on `--effect-records`. The run directory is `--effect-records` when given, else
`--outcomes-dir`. No shard reader takes the two files for shards (each finds
shards by suffix).

## `python -m effects collect-coverage` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--wording-cards PATH` | none | one card name per line; a coverage round over them |
| `--forge-editions-path DIR` | `../forge/forge-gui/res/editions/` | Forge's editions: no card no sealed pool deals (every listing an `Online`, `Funny` or `Other` edition's or a `[rebalanced]` section's, `Promo` editions not judged, or a name starting `A-`) is a unit or decked, in any round, and no record acting through one is credited; exit 1 when the folder is missing or holds no edition file; listed among the run manifest's inputs |
| `--forge-cards-path DIR` | `../forge/forge-gui/res/cardsfolder/` | Forge's card scripts: a card whose script uses the `MakeCard` API anywhere is excluded as the editions' cards are; a missing folder or one holding no script exits 1; listed among the run manifest's inputs |
| `--count-from DIR` | none | repeatable; an earlier run's records directory whose coverage counts toward satisfaction, read once at the start and never written |
| `--count-dropped-events` | off | as `match-outcomes` |
| `--max-records-per-game N` | 5000 | as `match-outcomes` |
| `--directed-fork-rules LIST` | none | a label only: rule ids written to every record's `aimed_at`; no directed fork runs, and no startup check applies |

`--wording-cards` beside `--only-cards` exits 1. A run with none of `--exclude-cards`,
`--split-from` and `--training-corpus` exits 1 (FR-058g). A `--count-from` directory that does not
exist, or that holds or is held by `--effect-records` or another `--count-from`, exits 1.

The castability verdict only ranks cards and never drops one. A separate rule applies to a card
the consult leaves unanswered while answering others: Forge's card database does not hold it, no
deck can name it, and it leaves the coverage unit and the decks. No share of such cards stops the
run. A warning prints their count, their share of the consulted pool and the first twenty names,
and says that a large share means `../forge` is older than the converted cards; the run's
`run.json` entry records `unresolved_cards`, `unresolved_share` and `unresolved_examples`.

A run counts a round only once it plays one. A run that plays rounds and writes no record in its
own shards (`<run id>.*`) exits 1; a run that plays none exits 0 when every unit was already done
and 1 when units remain that no deck could hold. A steered round (`--round steered`) that plays none exits 0 when no short pair is left and 1 when short pairs remain and no altered card could be made for any of them.

## Both collectors (existing)

| Flag | Bound | Exit |
|---|---|---|
| `--workers N` | 1 to 12 | 2 (usage) |
| `--decks-per-round`, `--target-records`, `--no-progress-rounds`, `--min-text-games`, `--altered-card-games`, `--steer-floor`, `--steer-altered-cards`, `--steer-iterations` | at least 1 | 2 (usage) |
| `--steer-min-gain`, and on every collecting command `--mana-cap`, `--interventions-per-game`, `--probes-per-game`, `--directed-forks-per-game` | at least 0 | 2 (usage) |
| `--stop-timeout` (default 600) | 1 to 3600 | 2 (usage) |
| `--recycle-seconds` (default 600) | 300 to 86400 | 2 (usage) |

Both take `--allow-degraded` (§ Match worker stop protocol, the workers' engine).

A missing `--exclude-cards`, `--only-cards`, `--split-from` or `--wording-cards` file exits 1
naming it, before any worker starts.

The run directory is `--effect-records` (or `--training-corpus`). It holds the shards at its top
level, `run.json`, every worker log and each round's progress file under `logs/`
(`logs/<run id>.<slot>.log`, `logs/<run id>.round-NNNN.progress.txt`), and the decks file the
workers read under `decks/` (`decks/coverage-decks.<run id>.txt`, `decks/altered-card-decks.<run id>.txt`).
After each round the collector scans the round's additions to the worker logs for failure lines
(`price_predictor.domain.worker_failures`: unresolved deck, random-player match error, match
error, worker gave up, hook, emitter, boundary step, unwritten game-end marker, withheld
records, fork score mismatch, fork fidelity, staging, JVM error and the rest, each found
anywhere in a line, since a worker's stdout and stderr interleave mid-line), prints them by kind,
prints the workers' hook-failure counts and fork refusals and how the round's workers ended (§ Match worker stop
protocol), and names any worker the kill could not end and still running. A log rotated twice
between two scans counts as `log_unread`; a line carrying the status line's prefix whose object
does not parse counts as `status_line_unreadable`; a JVM error is the JVM's own
`Exception in thread ` line, its out-of-memory and fatal-error banners, or the
`Fatal error: <throwable>` line `ToolMain`'s guard prints for a throwable ending a main. After counting a round's shards it prints how many
gen-3 games they hold without a game-end marker: a cut game credits no coverage card, held-out
text or altered card, as `build-corpus` drops it (the counters read the markers in the pass that
reads each shard; a damaged shard's game past the damage counts as cut; the cards a cut game
showed still count as shown). The running command's entry in `run.json`'s `invocations` records
`run_id` (the supervisor's), `caps` (every `CollectionCaps` field, resolved), `stop_timeout`,
`recycle_seconds`, `rounds`, `worker_failures` (kind to line count), `worker_failure_examples`
(kind to its first line), `hook_failures`, `fork_refusals`, `directed_fork_tally`, `worker_engine`,
`conversion` and `collection_version` (§ The conversion a collection joins against), `worker_stops`, `worker_survivors` (PIDs) and
`cut_games` (`{"before_rounds": n, "by_round": [n, …], "total": n}`, the games the counts left
out, the shards read before the first round apart). The castability consult and the sidecar
pass are one-shot JVMs killed after `max(3600, 600 + 0.1 × scripts handed over)` seconds: the
consult then ranks every card castable, the sidecar pass exits 1.

The first JVM any command starts removes the altered-card scripts a `collect-altered-cards` killed before
it could unstage them left in Forge's custom-cards directory (the files its staging list names),
and prints how many. A `collect-altered-cards` records itself as the staging's owner before its sidecar
pass stages anything (`.staged-by-effects.owner` beside `.staged-by-effects.list`: its PID and its
process start time) and drops the record when it unstages. While the recorded process runs, PID
and start time both matching (a reused PID is no owner), every other command leaves the staging in
place and prints that it did. A staging list that cannot be read is reported and stops nothing; an
entry that resolves outside the custom-cards directory is never deleted.

## Match worker stop protocol (`MatchWorkerMain`, every collecting command)

A match worker stops at a game end when asked, so the game it is playing ends normally, writes its
game-end marker, and its shard is closed whole. The request is a file, not a console signal.

| `-D` property | Value | Meaning |
|---|---|---|
| `worker.stop.file` | a path | the worker stops once a file exists at this path; its content is ignored; the worker never creates or deletes it |
| `worker.recycle.seconds` | integer, at least 1 | the worker stops at the first game end after this many seconds counted from its `main` start (before Forge is initialised); absent: never; malformed or below 1: exit 2 before Forge is initialised |

- Both properties are read with the worker's other properties, before Forge is initialised.
- The worker asks before each match and at the end of each game, once the game's recording is
  closed and its marker written. A request is honoured within the remainder of the game in progress
  (or before the next match starts, between matches). No game starts after it.
- A stop file present at startup, or created while Forge initialises, stops the worker before its
  first match, once initialisation is over, with the stop line.
- Stopping mid-match leaves the match unfinished: no `match-outcomes.txt`, `cards-played.txt` or
  progress-file line for it; the games it finished keep their records and markers.
- On stopping the worker closes its shard (the last block written), prints one stdout line and
  exits 0:
  `Worker: stopped at a game end (<reason>); <n> matches generated in this JVM; <g> games played; output closed, exiting 0`,
  `<reason>` being `stop file <path>` or `recycling after <seconds> s`, `<n>` the matches the JVM
  finished and `<g>` the games it played to their end, those of a match it left unfinished
  included. The line matches no worker-failure pattern.
- With either property set the worker prints at startup
  `Graceful stop: at a game end, when <path> exists[ or ]the JVM has run <seconds> s`.
- What a supervisor cannot rely on: a game has no time bound of its own, and a request made while
  the worker initialises Forge waits for the end of initialisation. A worker that has not exited
  within the supervisor's timeout after the request is killed (`taskkill /F /T`) as before, and the
  game it was playing has no marker.

What the supervisor does (`ForgeWorkerPool` under a `GracefulStop`, `price_predictor.infrastructure.forge_worker_pool` and `worker_stops`;
`collect-coverage`, `collect-altered-cards`, and `match-outcomes` with `--effect-records`):

| Flag | Default | Bound | Meaning |
|---|---|---|---|
| `--stop-timeout SECONDS` | 600 | 1 to 3600 (exit 2) | how long a worker asked to stop may take to end its game before it is killed |
| `--recycle-seconds SECONDS` | 600 | 300 to 86400 (exit 2) | `worker.recycle.seconds`; counted from the JVM's start, before Forge is initialised, so the floor outlasts twelve Forge starts at once: a lower value stops every worker before its first match |

- Each worker runs in a process group of its own (`CREATE_NEW_PROCESS_GROUP` on Windows, a
  session of its own elsewhere): a console Ctrl-C reaches the supervisor alone, never a worker
  JVM. A first Ctrl-C stops the workers as a run's end does; a second kills every worker still
  finishing its game at once, its game cut. The job object still ends the workers when the
  supervisor dies.
- Each worker gets its own stop file, `logs/<run id>.<slot>.stop` in the run directory, deleted
  before each worker of the slot is spawned and, once the pool's run has ended with every worker
  ended, deleted for every slot (kept while a worker the kill could not end survives), and
  `worker.recycle.seconds`. A stop file created by hand stops that slot's worker at its game's end
  and the pool starts a fresh one: a run is stopped by hand with Ctrl-C, once.
- To stop the workers (a round's end, the run's end, a shutdown, a first Ctrl-C) the supervisor
  creates every running worker's stop file, then kills at once each worker whose log holds no
  startup line since its spawn (still starting Forge, no game to cut, counted as
  `killed_starting`; one that prints the line meanwhile finds its stop file before its first
  match), and waits for each other worker to exit, killing (`taskkill /F /T`) one still running
  `--stop-timeout` seconds after the request.
- A worker that exits 0 with the stop line while the run continues recycled itself and is
  restarted at once, unless the run's stop condition (a round's match budget) already holds, when
  no worker is restarted. One that recycled itself having played no game (the stop line's
  `<g>` is 0) failed to start (its recycle time is shorter than a Forge start) and counts toward
  the failed-start rule; one that played games and finished no match (its first best-of-N match
  spans its recycle time) did not fail. A worker still running `--recycle-seconds` +
  `--stop-timeout` seconds after its start is killed, checked at every status line, and
  restarted: a game has no time bound, so this cuts a game that is merely long. The supervisor
  prints `Killing worker <slot> (PID <pid>), <age>s old: its game has not ended <timeout> past its
  <recycle> recycle time; the game it was playing is cut (no game-end marker: build-corpus drops
  it)`, the worker counts in `worker_stops.killed`, and its game, having no marker, is among the
  round's `cut_games` when records of it reached the shard: the shard writes in blocks of 256
  records, and records not yet flushed are lost with the worker, so a game with none flushed leaves
  nothing to count.
- At every status line (every 60 s) the supervisor also kills the longest-running worker
  (`taskkill /F /T`), as without the protocol, and restarts it, so a game that crawls past every
  game end a recycle waits for is cut. It passes over a worker whose log holds no startup line
  since its spawn (still starting Forge), one asked to stop and one it already tried to kill; when
  every worker is still starting Forge none is killed. It kills none once a stop has been asked of
  the workers (a round's end, the run's end, a shutdown, a first Ctrl-C). The overdue check above
  runs first at the same status line. The supervisor prints `Recycled longest-running worker
  <slot> (PID <pid>, age <age>s); the game it was playing is cut (no game-end marker: build-corpus
  drops it)`, the worker counts in `worker_stops.killed`, and its game is among the round's
  `cut_games` when records of it reached the shard, as above.
- Exit 0 with the stop line is a normal end, never a failure line or a crash. Exit 0 without it,
  or any other code, is a crash: the worker is restarted as before.
- The pool returns, and a round is counted, only once every worker has exited or been killed;
  the supervisor never exits before (the job object would kill the workers).
- The workers' ends are counted by how: `stopped` (asked, stop line), `recycled` (unasked, stop
  line), `killed` (mid-game, by the status line's recycle of the longest-running worker, the
  timeout, the recycle backstop or a second Ctrl-C: a game cut each), `killed_starting` (at a stop, still starting Forge: no game cut), `ended_otherwise`
  (asked, no stop line: a crash in the last game), `crashed` (unasked, no stop line), and
  `survived` (the kill could not end it). The round report prints them; `run.json`'s entry records them as
  `worker_stops`, beside the resolved `stop_timeout` and `recycle_seconds`.
- What a kill still loses: the game in progress, and nothing before it. The worker writes its
  block in flight at every game end, right after the game-end marker, so every finished game is
  on disk whole, its marker included, before the next game starts. The game in progress keeps
  the records it wrote in complete 256-record blocks, loses its last ≤255, and its end-of-game
  records (fired triggers, mana reservoirs, the outcome, the game-end marker) never come, so
  `build-corpus` drops the game whole and the collectors' counters credit nothing from it. A
  worker killed between two matches loses nothing.
- `match-outcomes` without `--effect-records` keeps no worker log, so a stop line cannot be read:
  its pool kills the longest-running worker every status interval, whether or not it is still
  starting Forge, and every worker at the end, as before, and `--stop-timeout` or `--recycle-seconds` without `--effect-records` exits 2.
  `draft play-draft-games`' workers have no stop protocol and are killed the same way.

A round of a collector ends this way: once the round's progress file counts `--decks-per-round`
matches (polled every 2 s), every worker is asked to stop and finishes the game it is playing (a
best-of-one match, which writes its progress line), a worker still starting Forge is killed at
once, and no worker is restarted, so the round plays at most one game per worker more than the
polling lets through, and ends at most one game's length (bounded by `--stop-timeout`) after its
budget, never waiting for a Forge start. Every round starts a fresh pool, so its workers start
Forge anew. A best-of-N match stopped after a game (match-outcomes) is
abandoned: it writes no outcome row and no progress line, while its finished games keep their
records and markers.

A match that threw prints `Error generating match: <message>` with its stack trace, as before;
when the match had a random player, `<message>` starts with `[random-player match] `, whatever failed
after the random player was drawn: the match's set-up, a game, a game's recording closing. An `Error`
(out of memory, a stack overflow) ends the worker; in a random-player match it first prints
`Error generating match: [random-player match] <error>` on stderr. A failure before the random player is drawn
(building or loading the decks) names no random player: the match had none yet.

A game whose marker could not be written prints, once per worker,
`Effect records: the game-end marker of game <game id> could not be written, so the game reads as cut (later failures are counted, not printed): <exception>`;
every such failure is counted under `game-end marker` in the worker's failure counts, the status
line's `hook_failures` (below).

A fork's failures are counted in the same counts, by kind of fork (`intervention`, `probe`,
`protection`, `directed`): `fork <kind> copy`, `fork <kind> score check`, `fork <kind> body`,
`fork <kind> write`, and `fork <kind> moved the live game` for a fork after which the live game's
timestamp, card id counters, random stream, players' life, poison, controllers, zone sizes or stack
size differ from before it, after which Forge's JVM-wide trigger id counter is lower than before it,
or whose game was restarted. The first copy, body or write failure of each kind prints
`Effect records: fork <kind> <step> threw, and is discarded (later failures are counted, not printed): <exception>`
with its stack; the first live-game change of each kind prints
`Effect records: fork <kind> moved the live game; before the fork: <marks>, trigger ids <n>; after: <marks>, trigger ids <n>[; the fork restarted its game] (later ones are counted, not printed)`.
A fork that declines for an expected reason is no failure: it is counted in a tally of its own,
the status line's `fork_refusals`.

Each worker prints its state and counts on one status line on stderr: at start-up whatever its
counts, then after each match and as it ends (a graceful stop, giving up, an `Error`), each time
only when a count changed since its last status line, so the last one holds the JVM's totals:
`Effect records: status: <JSON object>`. The object is one line of ASCII (every other character
written as a `\uXXXX` escape), with these members in this order, every count a running total of
the JVM:

| Member | Value |
|---|---|
| `lifetime` | the JVM lifetime's token, the one its shard's name carries |
| `hooks` | `{"mode": "patched" or "degraded", "gaps": [<gap>, …], "forge_build_commit": <commit>, "forge_build_dirty": <bool>, "connector_forge_commit": <commit>, "collection_version": <int>}`: one gap per required engine hook absent or whose listener is short of what the collectors read (`PatchHooks.gaps()`), `[]` when whole; the `Forge-Build-Commit` and `Forge-Build-Dirty` manifest entries of the jar `forge.game.Game` was loaded from, and the connector JAR's `Forge-Commit` and `Collection-Version` (`LoadedBuilds`), each `null` when its manifest names none (the version also when it is no positive integer) |
| `pinned_preferences` | `{"mulligan_rule": …, "filtered_hands": …, "performance_mode": …, "ui_language": …, "load_nonlegal_cards": …, "load_unknown_cards": …}`, the six Forge preferences as the engine holds them (`PinnedForgePreferences.inEffect()`) |
| `hook_failures` | `{"connector": {<hook>: <calls>}, "forge": {<slot>: <calls>}}`: the connector's failure counts (`HookFailures.counts()`), then Forge's own contained failures per hook slot, keys in name order |
| `fork_refusals` | `{"<kind> <reason>": <forks>}`, keys in name order |
| `directed` | the directed fork tally, `{}` while no rule has counted anything |

Example:
`Effect records: status: {"lifetime":"mf3k2a1b","hooks":{"mode":"patched","gaps":[],"forge_build_commit":"396b403122d80c6cb193e8c80c11e0259f78f9c3","forge_build_dirty":false,"connector_forge_commit":"396b403122d80c6cb193e8c80c11e0259f78f9c3","collection_version":1},"pinned_preferences":{"mulligan_rule":"London","filtered_hands":false,"performance_mode":false,"ui_language":"en-US"},"hook_failures":{"connector":{"game-end marker":1},"forge":{}},"fork_refusals":{"directed replace_card remembered, imprinted or exiled cards":2},"directed":{}}`.

The directed fork tally maps each rule id that has
counted anything, in name order, to an object holding all six counts, in this order: `matched` (a
boundary where the rule had not forked in its game and its precondition held), `drawn` (of
those, draws that came up a fork), `budget_blocked` (of those drawn, the game's
`--directed-forks-per-game` already spent), `taken` (forks taken, the budget spent, kept or
discarded), `kept`, and `precondition_threw` (precondition calls that threw, each read as not
met). `drawn - budget_blocked - taken` is the forks the forced play's dry run refused (counted
also in the refusal tally). A listed rule absent from the object has every count 0. Example
`directed` member:
`{"118.12b":{"matched":31,"drawn":9,"budget_blocked":2,"taken":7,"kept":7,"precondition_threw":0},"704.5f":{"matched":0,"drawn":0,"budget_blocked":0,"taken":0,"kept":0,"precondition_threw":3}}`.
A killed worker's counts are its last printed status line. The first throw of each rule's
precondition prints
`Effect records: directed rule <rule>'s precondition threw and reads as not met (later throws are counted in the directed fork tally, not printed): <exception>`
with its stack; the line is the failure kind `directed_precondition_threw`.

The supervisor's log scan reads these: `Error generating match: [random-player match] ` is the
failure kind `random_player_match_error`, counted apart from `match_error`; the marker line is
`game_end_marker_unwritten`; a fork's first-failure line is `fork_failed` and its live-game line
`fork_moved_live_game`. The status line is running counts per worker JVM, not a failure line,
and the only line the scan reads counts from: it parses everything after the prefix as one JSON
object and never splits it, so a reason, a gap or a rule id may hold any character. The scan keeps
each JVM lifetime's latest status line (told apart by `lifetime`), sums the counts over lifetimes
and slots, prints
them in the round report (collectors) or at the run's end (`match-outcomes`) — the refusals as
`Fork refusals over the run (expected, no failure): <n> <kind> <reason>, …`, at info level — and
records them in `run.json` as `hook_failures`: `{"connector": {hook: calls}, "forge": {slot:
calls}}`, `fork_refusals`: `{"<kind> <reason>": forks}`, keys in name order, and `directed_fork_tally`: `{rule: {matched, drawn, budget_blocked, taken, kept, precondition_threw}}`, rules in name order. Refusals count toward no failure kind, no failure threshold and no exit code.

The supervisor of every collecting command (`collect-coverage`, `collect-altered-cards`,
`match-outcomes --effect-records`) judges the workers' engine from the status lines at every
status line's log scan and at each round's end (`price_predictor.domain.worker_status.judge_engine`):

- The run's first status line names the engine: a `hooks.mode` other than `patched`, a
  non-empty `hooks.gaps`, a `forge_build_commit` or `connector_forge_commit` that is no full
  commit, a Forge build and connector that do not name one commit, a `collection_version` that is
  `null`, or one other than the `collection_version` the run's `run.json` records (the version of
  the JAR the run checked, when it records one) refuses the run. A line without the build members
  names no commit, and one without `collection_version` no version. The conversion's Forge commit
  takes no part.
- A later JVM lifetime whose `hooks` or `pinned_preferences` differ from the first's refuses the
  run, `--allow-degraded` or not.
- Once a worker named its shard (`Effect records: <shard> [mode=<mode>]`) a scan before the last,
  or at a round's or the run's end, or once a match was played, no JVM lifetime having printed a
  status line that parses refuses the run, `--allow-degraded` or not.
- On a refusal the supervisor prints `Stopping the run: <reason>` and ends the pool by the stop
  protocol, as a reached target does; the command then exits 1 with
  `<reason>. The records written before the stop stay under <run dir>`, the message in `run.json`'s
  outcome. The records already written stay in the run directory.
- `--allow-degraded` (off; on `match-outcomes` refused without `--effect-records`, exit 2) lets a
  run on an engine that is not whole go on, printing once
  `--allow-degraded: collecting on an engine that is not whole (worker lifetime <token>): <what is missing>`.
- `run.json` records the first lifetime's engine as `worker_engine`: `{"mode", "gaps",
  "pinned_preferences", "forge_build_commit", "forge_build_dirty", "connector_forge_commit",
  "collection_version"}` as the status line carries them, `null` while no worker has printed one.

The reason for an engine that is not whole:
`the Forge workers' engine is not whole (worker lifetime <token>): <what is missing>. A run collecting effect records needs every hook, Forge and the connector built at one commit, and the connector the run checked: install ../forge on its effect-record-hooks branch, then the connector JAR (src/effects/CLAUDE.md § The engine hooks), or pass --allow-degraded to collect anyway`,
`<what is missing>` being, joined by `; `: for a build naming no commit
`the worker's Forge build names no commit (its forge-game jar's manifest has no Forge-Build-Commit: a Forge built before its pom wrote one, or without git)`
or `the worker's connector JAR names no Forge-Commit in its manifest`; for a Forge build and a
connector naming two commits
`Forge build <commit> differs from connector built at Forge <commit>: the workers' engine is not the Forge the connector was built against`;
for a connector naming no version `the worker's connector JAR names no Collection-Version in its manifest`,
or another than the run's
`connector collection version <version> differs from the run's <version>: the workers' connector is not the JAR the run checked`;
`mode degraded (no effect-record hooks)` when the mode is not `patched`; then each gap. For
workers that print no status line:
`no worker lifetime printed a status line that parses (Effect records: status:), though the workers named their shards or played a match: the connector JAR was built before the line existed, or the line changed its shape, so the workers' engine cannot be judged. Rebuild the connector (mvn -f forge-connector/pom.xml install -DskipTests)`. For an engine that changed:
`worker lifetime <token> runs another engine than the run's first (lifetime <token>): <member> <first> -> <later>; …; a run's records come from one engine (was a Forge or connector jar installed during the run?)`.

## The conversion a collection joins against (every collecting command)

`python -m price_predictor convert` records, in its `run.json` entry, `conversion`:

| Exit of `ConvertMain` | `conversion` |
|---|---|
| 0, the scripts unchanged | `{"forge_commit", "forge_dirty", "script_digest", "sidecar_digest", "connector_digest"}`: the full HEAD of the Forge checkout holding `--cards-path` and `--tokens-path` read before the JVM starts (the paths sitting in two checkouts is refused as a bad configuration, exit 2), whether it has uncommitted changes to tracked files, the sha256 over every card script of both source trees (tree, relative path, size and content per `.txt` script, sorted; `converted_provenance.script_digest`), read before the JVM starts and again after it ends, and the sha256 over every sidecar of both trees (tree, relative path and size per sidecar, sorted; `converted_provenance.sidecar_digest`, the digest `build-corpus` writes as `sidecar_digest`), and the sha256 over the name and CRC of the connector JAR's key-code classes (`converted_provenance.connector_digest`: `ProvenanceKey`, `AbilityId`, `ProvenanceRecorder`, `ProvenanceResolver`, `ProvenanceSidecar`, `TraitKind`, `TraitScript`, `TraitSignatures`, `CopiedTraits`, `GrantedTraits`, `BatchConverter`, `FaceParser`, `ConvertMain` and their nested classes), empty when no JAR is built |
| 2 (refused before touching either tree) | absent |
| 0, the scripts changed while it ran (exit 1, `scripts: before <digest>, after <digest>: …`), any other, or Ctrl-C | `null`: the trees may have changed and the conversion is not whole |

The connector build writes the `../forge` checkout's HEAD into the fat JAR's manifest as
`Forge-Commit`, and the pom's `effects.collection.version` as `Collection-Version`
(`forge-connector/pom.xml`).

`collect-coverage`, `collect-altered-cards` (over their `--cards-folder` trees) and `match-outcomes
--effect-records` (over its `--cards-folder`), before any worker starts:

- A tree's conversion is read from its own `run.json`, else its parent's: the first whose
  `invocations` carry `conversion`, the latest such entry deciding.
- Exit 1, the message in `run.json`'s outcome, when a tree names no conversion
  (`the converted tree <tree> names no conversion: neither <tree>/run.json nor <parent>/run.json records one (the 'conversion' member convert writes). Reconvert it with 'python -m price_predictor convert'`),
  when the latest is `null` (`<run.json>: the last convert into this tree did not finish whole, …; reconvert it with --replace`)
  or names no full commit, when it names no `script_digest` (`<run.json>: its conversion names no script digest, so it was converted before the digest was recorded; reconvert the tree with --replace`),
  when the trees come from two conversions, when the JAR's manifest
  names no `Forge-Commit` (`rebuild the connector: its JAR <jar> names no Forge commit in its manifest, …; mvn -f forge-connector/pom.xml install -DskipTests`)
  or no `Collection-Version` (`rebuild the connector: its JAR <jar> names no Collection-Version in its manifest, so it was built before the version was recorded; mvn -f forge-connector/pom.xml install -DskipTests`),
  when the conversion records a `connector_digest` and the JAR's differs
  (`the converted tree was converted by connector key code <digest>, but the connector JAR <jar> has <digest>: …`; a conversion recorded without one is not compared), when the Forge checkout the workers read scripts from (`../forge`) is at another commit than the JAR's or is no git checkout,
  when its card tree holds a `cardsfolder.zip`, which Forge's card reader reads instead of the scripts beside it,
  and when the `script_digest` of the scripts the workers read (`forge-gui/res/cardsfolder` and `forge-gui/res/tokenscripts` of `../forge`, the trees `convert` reads by default) differs from the conversion's:
  `the Forge checkout is at <checkout commit>, but the connector was built at Forge <JAR commit>: the workers would play card scripts another commit wrote than the engine the JAR links (checkout <path>, connector JAR <jar>). Check out the connector's commit, or reinstall Forge and rebuild the connector`;
  `the Forge directory <path> is no git checkout, so the card scripts the workers read name no commit (connector JAR <jar>, built at Forge <JAR commit>); point ../forge at a checkout at the connector's commit`;
  `the Forge card tree holds <path>, which the workers read instead of the card scripts beside it, so no conversion names what they play; remove it`;
  `scripts: conversion <digest>, checkout <digest>: the workers would play other card scripts than the keys were converted from (checkout <path>, converted tree <run>). Reconvert the tree from this checkout, or check out the scripts the tree was converted from`.
  The conversion's Forge commit is compared with nothing: a Forge commit that changes no card script needs no reconversion.
  The collectors prefix the message with the command's name.
- A conversion with `forge_dirty` true, and a checkout with uncommitted changes to tracked files, are collected against, with a warning.
- The running command's `run.json` entry records `conversion`: `{"run", "forge_commit",
  "forge_dirty", "sidecar_digest", "checkout_dirty", "connector_digest", "script_digest"}`, `run` the conversion's run directory, `checkout_dirty` whether the checkout is dirty; and `collection_version`, the JAR's `Collection-Version`.

A plain `match-outcomes` (no `--effect-records`) writes no keyed record and reads no conversion.

## `python -m effects collect-altered-cards` (existing)

Takes `--count-dropped-events`, `--max-records-per-game`, `--directed-fork-rules`,
`--directed-forks-per-game` and `--directed-fork-probability` as `match-outcomes` does, with the same checks before any altered card is written; a refusal exits 1, as every collector refusal does.
Every record carries `aimed_at` (the listed rules, or `[]`; in a steered game, the rules of its
two decks). Before its first round and after each one it sets every listed rule's own fork probability
from the directed forks its shards hold, counting `--steer-floor` forks per counted polarity (the `count` of
`price_predictor.domain.directed_fork_probabilities.directed_fork_probability`): a rule's forks are the games holding a record
with `directed` set and `aimed_at` the rule (no cut game), its counted polarities are the `fires` and `does_not_fire`
polarities of the scenario variants the catalogue classifies into an operation and `rules/directed-fork-scenario-variants.tsv` lists as registered, and a fork counts under its scenario variant's polarity
(`other` is never counted; a rule with no such scenario variant keeps `--directed-fork-probability`). A fresh run starts every rule at 1; the
round's line is preceded by `directed fork probabilities: <rule> <p> (<shorter polarity>/<count>)`, the workers of the next round receive
`effect.directed.probability.<rule>`, and `run.json` keeps the last as `directed_rule_probabilities`. A protection keyword line of a source script swaps its quality for another of
`PROTECTION_QUALITY_WHITELIST` (FR-058) before any other perturbation of that line is tried.

| Flag | Default | Meaning |
|---|---|---|
| `--round untargeted\|steered` | `untargeted` | which altered-card round runs (FR-058a, FR-058c) |
| `--forge-editions-path DIR` | `../forge/forge-gui/res/editions/` | Forge's editions: no altered card, untargeted or steered, is made of a card no sealed pool deals (every listing an `Online`, `Funny` or `Other` edition's or a `[rebalanced]` section's, `Promo` editions not judged, or a name starting `A-`); exit 1 when the folder is missing or holds no edition file; listed among the run manifest's inputs |
| `--altered-card-games N` | 2 | games each altered card is played to |
| `--no-progress-rounds N` | 3 | rounds without a new game before an altered card retires |
| `--rule-counts PATH` | — | steered only, required there: `rule-counts` over the corpus being collected |
| `--steer-floor N` | 100 | records below which a (rule, polarity) is short |
| `--steer-altered-cards N` | 2000 | altered cards per iteration, split over the short pairs by shortfall |
| `--steer-min-gain N` | 1 | records of its short polarity an iteration must add to keep a rule |
| `--steer-iterations N` | 5 | iterations at most |
| `--continues RUN_ID` | none | repeatable; the supervisor run id of an interrupted run into the same `--effect-records`: its shards' games count before the first round |

`--variant-volume` is removed. Startup, exit 1: no holdout source (`--exclude-cards`,
`--split-from`, `--training-corpus`); `--round steered` without `--rule-counts`, or with a counts
file whose `generation` is not `gen-3`; `--continues` with `--round steered`, or naming a run id no
shard under `--effect-records` carries. A run that plays no round exits 0 when every altered card
already has its games, and 1 when altered cards remain that no deck could hold; one that plays rounds and
writes no record exits 1. The manifest's
inputs list `--altered-card-scripts`, which the run reads and extends, and `rules/` in the steered round.
A steered round's deck file adds a fourth column, the
deck's rule (`LABEL;SET_CODE;Card1|...|Card40;RULE`); the worker stamps every record of a game
whose decks carry one with `aimed_at` listing its two decks' rules. The loadable list is `loadable.lst` in the altered-card tree, never a `.txt` file, and a round
removes its staged altered cards from Forge's custom-cards directory when it ends (FR-058b).

## `python -m effects build-vocab` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--surface` | `script` | `prose` \| `script`; on `script` every line, a real card's as well as an altered card's, reads its script reading (root § 9.2) |

## `python -m effects build-corpus` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--forge-editions-path DIR` | `../forge/forge-gui/res/editions/` | Forge's editions, which decide the excluded cards; listed among the run manifest's inputs |
| `--forge-cards-path DIR` | `../forge/forge-gui/res/cardsfolder/` | Forge's card scripts: a card whose script uses the `MakeCard` API anywhere is excluded as the editions' cards are; a missing folder or one holding no script exits 1; listed among the run manifest's inputs |

Behaviour:

- Exit 1 unless every record carries `generation: 3`.
- Reads `rules/heads/` and `rules/scenarios/` once; writes the map snapshot and its digest. Exit 1
  before the survey, nothing under `--output` touched, when either holds nothing.
- Exit 1 naming shard and line on a corrupt gzip member before a shard's last, a line that does not
  decode or a `generation` naming none: before `--output` is cleared when the survey meets it, and
  saying the dataset was already cleared when the write pass meets it (a shard changed between the
  passes).
- Warns, naming every one, on raw shards whose size changed since the survey; the records past those
  the survey read in a shard go to no stratum (`dropped-unsurveyed` in `per_stratum`).
- Writes no `turn_action` record; counts them by subkind.
- Drops whole every gen-3 game whose shard holds no game-end marker, in both passes: its records
  go to no stratum (`dropped-cut` in `per_stratum`), the manifest counts the games in `cut_games`,
  and the build warns with the share of games dropped. Exit 1 before `--output` is touched when
  none of the gen-3 games has a marker.
- Writes no record any of whose acting keys is an excluded card's script (every listing of the
  card in `--forge-editions-path` is an `Online`, `Funny` or `Other` edition's or a `[rebalanced]`
  section's, or its name starts with `A-`, or its script under `--forge-cards-path` uses
  the `MakeCard` API) or an altered copy of one, in any stratum, in both passes: `dropped-excluded-card`
  in `per_stratum`; the manifest records `excluded_cards_digest`, inside its digest. Exit 1
  before `--output` is touched when the folder does not exist or holds no edition file.
- Writes a `curation` member on every record it writes, and each protection copy drawn as a
  synthetic record `<record_id>~pc<i>`.
- Exit 1 when it can already tell that a rule-test component misses its precision target, naming
  stratum, half and component; the probes, grids and deviance wait for the freeze. The corpus and its
  manifest are written before this exit. The thresholds (300 games a half, 0.1, 0.05) and `rules_dir`
  are config fields with no flag.

## `scripts/effect_knowledge_probes/run.py --freeze-probe-set` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--corpus DIR` | required | the curated corpus to freeze against |
| `--checkpoint PATH` | — | refused with `--freeze-probe-set` |
| `--probe-set-dir DIR` | `--reports-dir` (`output/effects/reports/`) | where the set is written |
| `--output DIR` | — | refused with `--freeze-probe-set` (exit 2, usage) |

Writes `<probe-set-dir>/selection-set-<corpus digest>.json` ([selection-set.md](selection-set.md)).
A set already there is never replaced: the same set again leaves the file as it is, another exits 1
and leaves it alone.
Exit 1, writing nothing, when a half holds fewer than 300 games, a component misses its precision
target, a balance rule cannot be met or a grid cell is empty, naming stratum, half and component.
`scripts/effect_sweep_arm.py --freeze-probe-set` runs the freeze as a first step, before training.

## `python -m effects train-effect-model` (existing)

| Flag | Default | Meaning |
|---|---|---|
| `--rule-mask hard\|soft` | hard | mask on added copies |
| `--deviance-floor F` | 0.04 | constant-prediction loss floor, in nats |
| `--ema-epochs E` | 1 | span of the averaged weights, from `max(end of warmup, curriculum switch + --steps-per-epoch)` |
| `--curriculum-rewarm-steps N` | 500 | steps over which the learning rate ramps linearly from 0 back to the scheduled rate at the curriculum switch; 0 turns it off |
| `--relation-values on\|off` | on | train the relation value tables |
| `--stratum-weight W` | 0.5 | card-disjoint share of the control score, in [0, 1] |
| `--patience N` | 5 | epochs without a new best control score |
| `--reports-dir DIR` | required | where the selection set frozen for `--corpus` is found, by the corpus digest; may change on a resume |
| `--e-dim` | 256 | was 64 |

Startup, exit 1 when:

- a record lacks `generation: 3`;
- the `--cards-folder` trees' sidecar digest is not the manifest's `sidecar_digest` (naming both);
- the manifest has no per-rule counts;
- no selection set exists for the corpus digest under `--reports-dir`, or the one there was frozen for another corpus or edited;
- `--curriculum-rewarm-steps` is negative;
- `--steps-per-epoch` is not a multiple of `--grad-accum` (refused naming both flags);
- resuming with a changed `--rule-mask`, `--deviance-floor`, `--ema-epochs`, `--stratum-weight`,
  `--relation-values` or `--curriculum-rewarm-steps`, or from a `resume.pt` that records no
  `--curriculum-rewarm-steps` (refused by that name).

During training, exit 1 when an epoch meets a component with nothing to score, naming stratum, half
and component.

Epoch line adds, per stratum: `probes`, `grids`, `rule_tests`, `deviance`, `score`; then `control`
and `best`; then a line `deviance by head:` giving per stratum each head's mean explained deviance
over the items it scored and their count (`per_entity`, `verdict`, `created_objects`, `global`; a
head with none not shown); then one line per stratum, `deviance items, <stratum>:`, giving every
item it scored grouped by head, the heads ` | `-separated, each item as `<term> <value>±<error>`
(the item's explained deviance this epoch clipped below at −1, and its frozen standard error under
the run's `--rule-mask`; `none` when no item is scored):
`deviance items, card-disjoint: per_entity affected 0.205±0.012 damage_taken 0.412±0.031 | verdict
can_play 0.300±0.020`; then a line of its own giving the control score's seconds against the
epoch's training seconds. Shard line adds `rel_k_norm` and `rel_v_norm` (pre-clip, last step of the shard).

## `python -m effects evaluate-effect-model` and the knowledge probes (existing)

`evaluate-effect-model`:

| Flag | Default | Meaning |
|---|---|---|
| `--reports-dir DIR` | required | where the selection set frozen for the corpus is found, by the corpus digest, as on `train-effect-model` |
| `--output DIR` | required | the directory the files the report names (the UMAP picture and its table) are written to, and the run directory (a run under `output/effects/<gen>/reports/`) |
| `--cards-folder DIR` | the folders `--checkpoint` recorded | the converted trees read; repeatable; refused, exit 1, when their sidecar digest is not the corpus manifest's `sidecar_digest`, naming both |
| `--abilities-root DIR` | required | the cache run `encode-abilities` wrote; each variant's cache is read only when its stamp names the checkpoint of that variant (`--checkpoint`, or the `--variant-checkpoint` of that name; none needed for `taxonomy`, compared on everything but the checkpoint hash), the vocabulary surface, the vocabulary hash and the trees' sidecar digest. The shipping cache unstamped or stamped otherwise exits 1, naming both values of each member; a baseline's prints its comparison as a `[skip]` line |

Exit 1 unless every record carries `generation: 3`, or when
the checkpoint's `input_layout` is not `gen-3`. It scores the reporting halves of the selection set
found by the corpus digest under `--reports-dir`, under the
checkpoint's recorded `--rule-mask`, `--stratum-weight` and `--deviance-floor`, and prints per stratum
`reporting-half <stratum>` (components and score) with each component's items (the deviance items
also summed up by head, then listed as the epoch line lists them, each with its frozen standard error), `rule-tests <stratum> reporting` per rule, and `reporting-half control` beside the checkpoint's `control_score` (the score of the epoch whose weights the file holds);
without a set it prints that the reporting half is skipped.

Each check prints when it is made, the three gates first, and the last line is the verdict, which names only gates 1 and 3 (gate 2 routes and never enters it):

| Last line | When |
|---|---|
| `SHIPS` | gates 1 and 3 both ran and both passed |
| `GATES FAILED: <gates>` | a gate failed; `(not measured: <gates>)` follows when the other gate was skipped |
| `GATES NOT MEASURED: <gates>` | no gate failed and a gate was skipped (no identity checkpoint, no ability cache) |

A reported check that raises (the UMAP picture, a breakdown, the reporting half, a geometry check) prints `[skip] <check>: <ExceptionType>: <message>`, its traceback goes to the log, and the exit code stays 0; an exception in a gate fails the run. The reported checks the base spec lists and no code builds print `[todo]` on every run: scaling calibration, the identity variant on the game-disjoint split, the state-only floor per kind, the taxonomy comparison on held-out prediction and decodability, the no-state comparison on decodability, the ward canary and scaling calibration, and the shared-text, novel-combination and numeric-extrapolation strata, beside the two FR-116 checks.

`scripts/effect_knowledge_probes/run.py --checkpoint PATH`:

| Flag | Default | Meaning |
|---|---|---|
| `--half both\|selection\|reporting` | both | the selection set's halves read and reported |
| `--probe-set-dir DIR` | `--reports-dir` | where the selection set is read |
| `--output DIR` | `<reports-dir>/knowledge-probes-<checkpoint>-<date>/` | the report directory, the run directory |
| `--probe-records N` | 1000 | qualifying records each gen-3 probe reads per half |
| `--probe-per-game N` | 3 | of those, at most per game |

`--games-per-stratum` and `--items-per-target` are gone: the run reads the frozen set. `combat_grid.py`,
`evasion_grid.py`, `damage_grid.py` and `ladder_check.py` take `--half reporting|selection|both`
(default reporting) and `--probe-set-dir`; `combat_grid.py` takes `--blocks one|several` (default
one). Scorecards carry the selection set's digest and, per stratum and half, the probes, grids, rule
tests and § 14.5 probes.

## Paths every run names (existing commands)

Every file a command writes under `output/` or `models/` goes where a flag says, and every file it
reads there is named by a flag.

| Command | Flag | Default | Meaning |
|---|---|---|---|
| `sealed train-encoder` | `--winnability-labels-output PATH` | `winnability-labels.txt` in `--model-output` | the per-card win-rate table |
| `price_predictor check-convert` | `--report PATH` | `check_report.txt` in `--output-path` | the full report; its directory is the run directory |
| `price_predictor predict sklearn` | `--model-path PATH` | `models/price-predictor/sklearn/latest.joblib` | the model predicted with |
| `price_predictor predict transformer` | `--model-path DIR` | `models/price-predictor/transformer/` | the directory of the model's `latest.pt` |
| `price_predictor serve` | `--transformer-path DIR` | `models/price-predictor/transformer/` | the optional transformer's directory |
| `scripts/effect_embedding_probes/*.py` | `--output DIR` | `<reports-dir>/embedding-probes-<checkpoint>-<date>/`; one of `--reports-dir` and `--output` is required | the battery's report directory, shared by every script given it |
| `scripts/effect_sweep_arm.py` | `--cache-dir DIR` | required, under `output/` | the arm's ability cache |
| `scripts/effect_sweep_arm.py` | `--reports-out DIR` | required, under `output/` | the arm's probe reports; the evaluation's files go to `DIR/evaluation/` |
| `sealed encode-cards` | `--card-embeddings-path DIR` | beside each card in `--cards-path` | the `.npz` card embeddings, laid out like `--cards-path` (a `cache` run directory); the run directory, made for it; `--clean` deletes the `.npz` files of this directory only |
| `sealed build-decks`, `pick-decks`, `playtest-scorer`, `train-scorer`, `train-picker`; `draft generate-draft-data`, `train-draft-agent`, `train-draft-agent-rl`, `train-draft-agent-online`, `validate-builder` | `--card-embeddings-path DIR` | beside the cards in `--cards-path` | where the `.npz` card embeddings are read; resumable on the four offline trainers |
| `draft train-draft-agent`, `train-draft-agent-rl` | `--checkpoint-dir DIR` | required; on `--resume`, the directory the resumed run recorded | `latest.pt` and `<timestamp>.pt`; the run directory; resumable |
| `draft train-draft-agent-online` | `--checkpoint-dir DIR` | required | `latest.pt`, the snapshots and `best_<timestamp>.pt`; the run directory, holding `run.json` and the worker log under `logs/` |
| `draft generate-draft-data` | `--logs-dir DIR` | required | the live-seat worker's `worker-<run id>.log` |

`scripts/effect_sweep_arm.py` passes its `--probe-set-dir` to `evaluate-effect-model` as
`--reports-dir`.
