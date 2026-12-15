# Quickstart: Ability effect model — generation 3

**Feature**: `025-ability-effect-model-gen3`
Run plan and rationale: [`../../experiments/2026-10-30-effect-model-gen3-design.md`](../../experiments/2026-10-30-effect-model-gen3-design.md).
Base walkthroughs: [`../023-ability-effect-model/quickstart.md`](../023-ability-effect-model/quickstart.md),
[`../024-ability-effect-model-gen2/quickstart.md`](../024-ability-effect-model-gen2/quickstart.md).

The whole chain of commands for generation 3, from an empty `output/` and `models/` to the report.
Every path follows the artifact layout (`.claude/skills/artifact-layout/SKILL.md`): everything the
effects work reads or writes is under `output/effects/` and `models/effects/`, each run in its own
run directory, and no command relies on a default path. Python runs with `-u`, and long commands
print periodic progress.

## Paths and the launcher

Commands are PowerShell, run from the repository root. The interpreter is
`.venv\Scripts\python.exe` (a bare `python` is the system interpreter, without the project's
dependencies). Paste this block once per session; no command below needs editing.

- `$stage0` is the day the Stage 0 runs started, the date in their `inputs\` directory names, not
  today: `2026-12-06` for the runs that wrote `output\effects\gen3\inputs\2026-12-06-*`.
- Every later run's directory is `<parent>\<start>-<slug>`, its start date held in a variable set
  on the line before its directory's (`$pilotStart` before `$pilot`). A run's start date is the day
  it started, and a run that is resumed or restarted keeps its directory. `Run-Start` gives the
  date of the directory of that slug already under the parent, and today when there is none, so a
  block pasted again, on any day, resumes a run rather than moving it to a new directory. The
  variable is set only while unset, so a date set by hand is kept. To start a new run of a slug
  that already has a directory, set its variable to today before pasting
  (`$pilotStart = "2026-11-20"`); with two directories of one slug, `Run-Start` stops and asks for
  the date.
- What a command needs from you and no layout gives (the pilot's flags, a shard path) is a variable
  you set before pasting the block, named at each stage. `Set-StrictMode -Version 2.0` makes a
  command naming an unset variable fail before it starts ("The variable '$runFlags' cannot be
  retrieved because it has not been set"); `Set-StrictMode -Off` lifts it. No `<` or `>` is left
  in a command: inside `cmd /c` they are redirections.

```powershell
$env:PYTHONPATH = "src;."
$py     = ".venv\Scripts\python.exe"
$gen2   = "output\effects\gen2"
$gen3   = "output\effects\gen3"
$models = "models\effects\gen3"
Set-StrictMode -Version 2.0

# The day a run started, for its directory <parent>\<start>-<slug>: the date of the directory of that
# slug already under <parent> (a resumed or restarted run keeps it), else today.
function Run-Start($parent, $slug) {
    $named = '^\d{4}-\d{2}-\d{2}-' + [regex]::Escape($slug) + '$'
    $runs = @(Get-ChildItem -Directory -Path $parent -ErrorAction SilentlyContinue | Where-Object { $_.Name -match $named })
    if ($runs.Count -gt 1) {
        throw "Several '$slug' runs under ${parent}: $(($runs | ForEach-Object { $_.Name }) -join ', '). Set this run's start date variable to the day the one you mean started."
    }
    if ($runs.Count -eq 1) {
        $date = $runs[0].Name.Substring(0, 10)
        Write-Host "${slug}: the run started on $date"
        return $date
    }
    $date = Get-Date -Format yyyy-MM-dd
    Write-Host "${slug}: a new run, started on $date"
    return $date
}

# Inputs every later step reads. Stage 0 wrote the keyword table and the holdout on the day $stage0
# names, and the vocabulary, on the script surface, on a day of its own.
$stage0   = "2026-12-06"
$cards    = "--cards-folder $gen3\converted\cardsfolder --cards-folder $gen3\converted\tokenscripts"
$kw       = "$gen3\inputs\$stage0-keyword-definitions\keyword-definitions.json"
if (-not (Test-Path variable:vocabStart)) { $vocabStart = Run-Start "$gen3\inputs" script-vocab }
$vocab    = "$gen3\inputs\$vocabStart-script-vocab\vocab.txt"
$holdout  = "$gen3\inputs\$stage0-holdout-cards\holdout-cards.txt"
$tokens   = "--vocab-path $vocab --keyword-definitions $kw"
# The altered-card tree every altered-card run extends, and stage 5's rule counts the steered round reads.
if (-not (Test-Path variable:alteredCardsStart)) { $alteredCardsStart = Run-Start "$gen3\inputs" altered-card-scripts }
$alteredCards = "$gen3\inputs\$alteredCardsStart-altered-card-scripts"
if (-not (Test-Path variable:countsStart)) { $countsStart = Run-Start "$gen3\inputs" rule-counts }
$counts   = "$gen3\inputs\$countsStart-rule-counts\rule-counts.json"

# The directed-fork list, as the comma-separated value --directed-fork-rules takes.
$rules = (Get-Content rules\directed-fork-rules.txt | Where-Object { $_.Trim() -and -not $_.StartsWith('#') }) -join ','
# Stage 1's records per polarity of each listed rule, which match-outcomes steers its directed forks from.
if (-not (Test-Path variable:probabilitiesStart)) { $probabilitiesStart = Run-Start "$gen3\inputs" directed-fork-probabilities }
$probabilities = "$gen3\inputs\$probabilitiesStart-directed-fork-probabilities\directed-fork-probabilities.json"

# Runs a command with its console in its run directory's console.log, the command as its first line.
function Run-Logged($run, $cmd) {
    New-Item -ItemType Directory -Force $run | Out-Null
    $cmd | Out-File -Append -Encoding ascii "$run\console.log"
    cmd /c "$cmd >> `"$run\console.log`" 2>&1"
}
```

`Run-Logged` sends the console to the file alone, so that a Ctrl-C reaches the command and
nothing else. Follow a run from a second window with
`Get-Content "$pilot\console.log" -Wait -Tail 20` (any run's directory variable in place of
`$pilot`). Each command writes its own `run.json` in its run
directory; when a run ends, fill `purpose` there and set `status` to `keep`, `scratch` or
`superseded`.

Every command below writes only inside the run directory its flags name.
`scripts/rules_catalogue.py directed-rules` also rewrites three files under `rules/`, which are
committed.

## Prerequisites

- `../forge` on `effect-record-hooks` holding the card scripts the converted tree was converted
  from (`script_digest` of `conversion` in `$gen3\converted\run.json`), its modules installed with
  `mvn -pl forge-core,forge-game,forge-ai -am install -DskipTests` run from `../forge`; then
  `mvn -f forge-connector\pom.xml install -DskipTests`. Every collecting command refuses scripts
  whose digest differs from the conversion's, a `../forge` HEAD other than the connector JAR's
  `Forge-Commit`, and workers on Forge jars built at another commit (`Forge-Build-Commit`) or a
  connector at another `Collection-Version` than the one the run checked.
- No Maven build or install of Forge or the connector while a collection's workers run: they load
  those jars. Python work, its tests included, may go on beside a collection.
- Gen-2's raw shards and converted trees under `output\effects\gen2\`, for stage 1's counts; without
  them, the counts committed in `rules/` serve (stage 1).
- `resources\AllPrintings.json`.

## Stage 0 — the generation's converted trees and inputs

```powershell
Run-Logged "$gen3\converted" "$py -u -m price_predictor convert --cards-path ..\forge\forge-gui\res\cardsfolder --tokens-path ..\forge\forge-gui\res\tokenscripts --output-path $gen3\converted\cardsfolder --tokens-output-path $gen3\converted\tokenscripts"
Run-Logged (Split-Path $kw)      "$py -u -m effects extract-keyword-definitions --output $kw"
Run-Logged (Split-Path $vocab)   "$py -u -m effects build-vocab --surface script $cards --keyword-definitions $kw --vocab-path $vocab"
Run-Logged (Split-Path $holdout) "$py -u -m effects holdout-cards $cards --printings-path resources\AllPrintings.json --out $holdout"
```

Check: `$gen3\converted\` holds `run.json`, `console.log`, `cardsfolder\` and `tokenscripts\`, and
every converted card has its `.provenance.json` sidecar; `run.json`'s entry holds `conversion` with
the Forge commit and the `script_digest` of the scripts converted: every collection refuses a tree
converted from other card scripts than its workers read.
The generation is converted once, before its first record is collected: records name their
abilities by provenance keys that join against these sidecars.

## Stage 1 — detectors and per-rule counts on gen-2 (story 1)

Set first: `$gen2Variants`, gen-2's variant-script tree (its run directory under `$gen2\inputs\`).

```powershell
& $py scripts\rules_catalogue.py validate
if (-not (Test-Path variable:gen2CountsStart)) { $gen2CountsStart = Run-Start "$gen2\inputs" rule-counts }
$gen2Counts = "$gen2\inputs\$gen2CountsStart-rule-counts"
Run-Logged $gen2Counts "$py -u -m effects rule-counts --records-dir $gen2\records --cards-folder $gen2\converted\cardsfolder --cards-folder $gen2\converted\tokenscripts --altered-card-scripts $gen2Variants --rules-dir rules --workers 10 --output $gen2Counts\rule-counts.json"
Run-Logged (Split-Path $probabilities) "$py -u scripts\rules_catalogue.py directed-rules --counts $gen2Counts\rule-counts.json --cards-folder $gen3\converted\cardsfolder --forge-editions-path ..\forge\forge-gui\res\editions --forge-cards-path ..\forge\forge-gui\res\cardsfolder --probabilities-output $probabilities"
```

Check: `validate` passes with every scenario declaring a detector or `none` and every non-base
scenario variant classified. The printed table and the written `rule-counts.json` agree. Review the listed
records against Forge, starting with `rules/FINDINGS.md`'s suspected departures, and record outcomes
on the scenarios. The counts decide which rules to enable for directed forks and coverage rounds:
`directed-rules` writes `rules/directed-fork-rules.txt`, `rules/coverage-wording-cards.txt` and
the part of the counts they are decided from, `rules/directed-fork-counts.json`, from them; record that choice in the gen-3 record.
It also writes `$probabilities`, each listed rule's records on its registered polarity, from which every
`match-outcomes` run below computes the rule's directed-fork probability and recomputes it as its
workers keep forks; its console, the per-rule table, is that run directory's `console.log`.

On a machine without the gen-2 shards, skip `rule-counts` and decide from the counts committed
beside the list, `rules/directed-fork-counts.json`:

```powershell
Run-Logged (Split-Path $probabilities) "$py -u scripts\rules_catalogue.py directed-rules --counts rules\directed-fork-counts.json --cards-folder $gen3\converted\cardsfolder --probabilities-output $probabilities"
```

It rewrites the same three files under `rules/` (with LF line endings): `git diff
--ignore-cr-at-eol rules` shows what changed in content; commit a content change before the first
collection, and `git checkout -- rules` restores the files that changed only in their line endings.

## Stage 2 — the relation-aware trunk (story 4, no gen-3 data)

Set first: `$gen2Shard`, one fixed gen-2 curated shard (a file under `$gen2\corpus\`).

```powershell
& $py -m pytest tests\unit\effects\domain\test_relation_attention.py
if (-not (Test-Path variable:gen2TrunkStart)) { $gen2TrunkStart = Run-Start "$gen2\reports" trunk-step }
$gen2Trunk = "$gen2\reports\$gen2TrunkStart-trunk-step"
Run-Logged $gen2Trunk "$py -u scripts\measure_trunk_step.py --shard $gen2Shard --batch-size 32 --output $gen2Trunk\trunk-step.json"
```

Check: the four layer properties pass; the step fits 8 GB; record step time, peak memory and the
relation-triple count per record in the gen-3 record.

## Stage 3 — gen-3 collection pilot (story 2)

A pilot is a scratch run: nothing outside `scratch\` reads it.

Set first: `$pilotFlags`, the pilot's other `match-outcomes` flags (its decks, match budget and
sampling rates), `""` for none.

```powershell
if (-not (Test-Path variable:pilotStart)) { $pilotStart = Run-Start "$gen3\scratch" pilot }
$pilot = "$gen3\scratch\$pilotStart-pilot"
if (-not (Test-Path variable:pilotChecksStart)) { $pilotChecksStart = Run-Start "$gen3\scratch" pilot-checks }
$pilotChecks = "$gen3\scratch\$pilotChecksStart-pilot-checks"
Run-Logged $pilot "$py -u -m sealed match-outcomes --workers 6 --effect-records $pilot --cards-folder $gen3\converted\cardsfolder --outcomes-dir $pilot --count-dropped-events --directed-fork-rules 704.5f --directed-fork-probability 1 $pilotFlags"
Run-Logged $pilotChecks "$py -u -m effects validate-corpus --effect-records $pilot $cards --altered-card-scripts $alteredCards"
Run-Logged $pilotChecks "$py -u -m effects field-coverage --effect-records $pilot"
Run-Logged $pilotChecks "$py -u -m effects rule-counts --records-dir $pilot $cards --altered-card-scripts $alteredCards --rules-dir rules --workers 10 --output $pilotChecks\rule-counts.json"
```

Check: every record carries `generation: 3`; every § 8.13 field is non-constant in `field-coverage`
or listed as constant or absent with a reason the operator accepts; the dropped-event table is printed
with the count of `mana_produced` events whose `mana_by_color` is empty; no trigger record holds a
death of the state-based loop its trigger arrived in; directed-fork records carry `aimed_at`,
`directed`, `fork = true`. Record gzipped bytes per game and games per hour against a gen-2 run with
the same flags; if bytes per game more than double, raise it before stage 5.

`build-corpus` over a pilot judges the rule-test component alone, which a few dozen frequent rules
already pass, so it exits 0; the freeze exits 1 on a pilot, whose halves hold fewer than 300 games.
Read the manifest anyway; the freeze is not run on a pilot.

## Stage 4 — the map rerun after each layout change (story 5)

After each input or output change lands, update `rules/MODEL-FIELDS.md`, rerun the heads workflow
(`scripts/rules_heads_workflow.js`), then:

```powershell
& $py scripts\rules_catalogue.py gen3-fields
```

Check: the rules newly learnable are printed and committed with the change.

## Stage 5 — full collection, coverage and altered cards

Before the first long run, the fork fidelity audit (T181): collect for 20 minutes into a scratch run
directory, stop the run, and count the `fork fidelity:` lines by field in its `logs/` worker logs
(the run's end prints their total as `fork_fidelity`). Then run `validate-corpus` on the scratch
run: its watched line "fork records whose copy left something out" gives the share of fork records
carrying each `copy_dropped` kind, and the share of forks (fork records grouped by game, game turn
and kind of fork; the wire names no fork, so the count is a lower bound). The workers' status line
(`Effect records: status: {…}`) counts, in its `hook_failures`, the forks whose copy, score
check, body or writer threw, as `fork <kind> copy`, `fork <kind> score check`, `fork <kind> body` and
`fork <kind> write`, and the forks that changed the live game, as `fork <kind> moved the live game`;
its `fork_refusals` counts the forks that declined, by kind and reason, and wrote nothing. None of
these discards a record. The audit reads a fork's copy as it was taken, before any perturbation: it
cannot tell what a fork did after that, and it never sees a fork that wrote nothing, which only the
refusal and failure counts account for.

```powershell
if (-not (Test-Path variable:auditStart)) { $auditStart = Run-Start "$gen3\scratch" fork-fidelity }
$audit = "$gen3\scratch\$auditStart-fork-fidelity"
if (-not (Test-Path variable:auditChecksStart)) { $auditChecksStart = Run-Start "$gen3\scratch" fork-fidelity-checks }
$auditChecks = "$gen3\scratch\$auditChecksStart-fork-fidelity-checks"
Run-Logged $audit "$py -u -m sealed match-outcomes --workers 6 --effect-records $audit --cards-folder $gen3\converted\cardsfolder --outcomes-dir $audit --random-player-share 0.25 --random-player-probability 0.5 --interventions-per-game 4 --probes-per-game 4 --directed-fork-rules $rules --directed-fork-probabilities $probabilities --count-dropped-events"
Run-Logged $auditChecks "$py -u -m effects validate-corpus --effect-records $audit $cards --altered-card-scripts $alteredCards"
```

The collection itself, one run directory per collecting command under `$gen3\records\`. Set
first:

- `$runFlags`, the flags all six collecting commands take (`--workers`, the three decision-sampling
  rates, the fork and random-player flags). Gen 3 keeps gen-2's rates, with the three
  decision-sampling rates at their defaults:
  `$runFlags = "--workers 6 --count-dropped-events --random-player-share 0.25 --random-player-probability 0.5 --interventions-per-game 4 --probes-per-game 4"`;
- `$coverageFlags`, the budget flags of `collect-coverage` (`--decks-per-round`,
  `--target-records`, `--no-progress-rounds`), `""` for its defaults;
- `$variantFlags`, the budget flags of `collect-altered-cards` (`--decks-per-round`,
  `--no-progress-rounds`; it takes no `--target-records`), `""` for its defaults;

The any-target coverage round's `--wording-cards` file (FR-038), `$anyTargetCards`, is every card
with an activated `AB$ DealDamage` line targeting `ValidTgts$ Any`, one lower-case name per line,
less the excluded cards (listed only by Online, Funny or Other editions, Promo editions aside; Alchemy's rebalanced `A-` cards; cards whose script uses the `MakeCard` API).
The block below sets it, and writes it with `scripts/any_target_cards.py` when its run directory
holds none (the 2026-12-06 list holds 240 cards, every one with converted text):

```powershell
if (-not (Test-Path variable:anyTargetStart)) { $anyTargetStart = Run-Start "$gen3\inputs" any-target-cards }
$anyTargetCards = "$gen3\inputs\$anyTargetStart-any-target-cards\any-target-cards.txt"
if (-not (Test-Path $anyTargetCards)) { Run-Logged (Split-Path $anyTargetCards) "$py -u scripts\any_target_cards.py --forge-cards-path ..\forge\forge-gui\res\cardsfolder --forge-editions-path ..\forge\forge-gui\res\editions --cards-folder $gen3\converted\cardsfolder --output $anyTargetCards" }
```

At these rates, without the random player, the 2026-12-06 pilot wrote about 0.37 MB of shards per
game and played about 2,650 games an hour at `--workers 6`: 100,000 games take about 37 GB and
about a day and a half. `build-corpus`'s survey holds about 590 bytes per record read, about 12 GB at 100,000 games
(200 records a game).

Run the seven commands one at a time, each after the one before it has ended. `match-outcomes` has
no match budget: it plays until one Ctrl-C, then lets every worker finish its game, and has ended
when `console.log` shows `Done.` and the prompt is back. A collector ends itself when every card is
satisfied or retired.

```powershell
if (-not (Test-Path variable:fullStart)) { $fullStart = Run-Start "$gen3\records" full-strength }
$full      = "$gen3\records\$fullStart-full-strength"
if (-not (Test-Path variable:depletedStart)) { $depletedStart = Run-Start "$gen3\records" depleted }
$depleted  = "$gen3\records\$depletedStart-depleted"
if (-not (Test-Path variable:anytargetStart)) { $anytargetStart = Run-Start "$gen3\records" coverage-any-target }
$anytarget = "$gen3\records\$anytargetStart-coverage-any-target"
if (-not (Test-Path variable:wordingStart)) { $wordingStart = Run-Start "$gen3\records" coverage-wording }
$wording   = "$gen3\records\$wordingStart-coverage-wording"
if (-not (Test-Path variable:untargetStart)) { $untargetStart = Run-Start "$gen3\records" altered-cards-untargeted }
$untarget  = "$gen3\records\$untargetStart-altered-cards-untargeted"
if (-not (Test-Path variable:steeredStart)) { $steeredStart = Run-Start "$gen3\records" altered-cards-steered }
$steered   = "$gen3\records\$steeredStart-altered-cards-steered"

Run-Logged $full      "$py -u -m sealed match-outcomes --effect-records $full --cards-folder $gen3\converted\cardsfolder --outcomes-dir $full --directed-fork-rules $rules --directed-fork-probabilities $probabilities $runFlags"
Run-Logged $depleted  "$py -u -m sealed match-outcomes --effect-records $depleted --cards-folder $gen3\converted\cardsfolder --outcomes-dir $depleted --exclude-cards $holdout --directed-fork-rules $rules --directed-fork-probabilities $probabilities $runFlags"
Run-Logged $anytarget "$py -u -m effects collect-coverage --effect-records $anytarget $cards --forge-editions-path ..\forge\forge-gui\res\editions --forge-cards-path ..\forge\forge-gui\res\cardsfolder --wording-cards $anyTargetCards --exclude-cards $holdout --count-from $depleted $runFlags $coverageFlags"
Run-Logged $wording   "$py -u -m effects collect-coverage --effect-records $wording $cards --forge-editions-path ..\forge\forge-gui\res\editions --forge-cards-path ..\forge\forge-gui\res\cardsfolder --wording-cards rules\coverage-wording-cards.txt --directed-fork-rules $rules --exclude-cards $holdout --count-from $depleted --count-from $anytarget $runFlags $coverageFlags"
Run-Logged $untarget  "$py -u -m effects collect-altered-cards --round untargeted --effect-records $untarget --forge-cards-path ..\forge\forge-gui\res\cardsfolder --forge-editions-path ..\forge\forge-gui\res\editions --altered-card-scripts $alteredCards $cards --exclude-cards $holdout $runFlags $variantFlags"
Run-Logged (Split-Path $counts) "$py -u -m effects rule-counts --records-dir $gen3\records $cards --altered-card-scripts $alteredCards --rules-dir rules --workers 10 --output $counts"
Run-Logged $steered   "$py -u -m effects collect-altered-cards --round steered --rule-counts $counts --directed-fork-rules $rules --effect-records $steered --forge-cards-path ..\forge\forge-gui\res\cardsfolder --forge-editions-path ..\forge\forge-gui\res\editions --altered-card-scripts $alteredCards $cards --exclude-cards $holdout $runFlags $variantFlags"
```

The `match-outcomes` run without `--exclude-cards` plays full-strength pools and feeds the
card-disjoint stratum; every other run keeps the held-out cards out. `$alteredCards` is one tree shared
by every altered-card run (an altered card is reused by its digest). Every reader given `$gen3\records` walks
every run under it.

The steered round runs last, on counts of everything collected before it (FR-058c); `--steer-floor` counts every source of the counts, fork records included. Every
collecting command takes the same three decision-sampling rates (FR-059a).

Each collecting command's run directory is its `--effect-records`: the `match-outcomes` runs keep
`match-outcomes.txt` and `cards-played.txt` there beside the shards (`--outcomes-dir`), worker logs under `logs/`,
their failure lines printed as the run goes (after each round on a collector, at each status line
on `match-outcomes`) and kept in `run.json`. A `collect-coverage` run in a new run
directory passes each earlier run's directory as `--count-from`, so their coverage counts. An
interrupted `collect-altered-cards` restarts into the same directory with the same `--seed` and
`--continues <run id>`, the run id its `run.json` records.

A collector's round end lets every worker finish the game it is playing (at most
`--stop-timeout`, 600 s, before a kill), and workers recycle themselves at a game end
(`--recycle-seconds`, 600 s, at least 300). A run's games are cut by a crash, by the kill of the
longest-running worker at every status line (every 60 s; it passes over a worker still starting
Forge), which ends a game that crawls (about one in 400 lasts 8 to 20 minutes), by a kill past
the timeout, by a game outlasting its worker's recycle time by `--stop-timeout`, or by a second
Ctrl-C. Each round's report and `run.json` say how the workers ended (`worker_stops`) and how
many cut games the counts left out (`cut_games`). Before launching a collection, know that:

- The Forge jars and the connector must be built from the commits the prerequisites name: the
  supervisor stops a run whose workers' engine is not whole or not built at the run's conversion
  commit, and a collecting command refuses to start over a tree converted at another commit than
  its connector JAR's.
- To stop a run by hand, press Ctrl-C once: it reaches the supervisor alone, which asks every
  worker to finish its game and waits up to `--stop-timeout`. A second Ctrl-C kills the workers
  at once, cutting their games. Creating a worker's stop file by hand does not stop the run: the
  pool starts a fresh worker in its place.
- Every round starts a fresh pool, so the workers start Forge anew each round; a round ends up
  to `--stop-timeout` after its match budget is reached, and never waits for a worker still
  starting Forge (it is killed, with no game to cut).
- Under `match-outcomes`' best of N, a worker that recycles itself mid-match abandons the match
  in flight: it writes no outcome or cards-played row, and the games it finished keep their
  records and markers.
- A kill loses the game in progress only: every finished game is on disk whole, its marker
  included, before the next one starts.

After the first full gen-3 round, the directed-fork list is decided from gen-3 counts. Until then
it stays as Stage 1 decided it from gen-2's counts: a pilot is too small to say which rules are
rare, and its directed forks count as records of the rules they forced. Run `directed-rules` on
`$counts`, the round's `rule-counts` above. It decides the list from the `forge_ai` and
`random_player` records alone: `aimed` records are the directed forks' own, and `fork` records
re-record a live moment, so a rule whose polarity only they show (118.12b's `fires` polarity in the
2026-11-21 review pilots) stays on the list. The probabilities file still counts the `aimed`
records toward a polarity. The command rewrites the three files
under `rules/` in place; show every rule that enters or leaves the list, with its counts, and
change it only with the user's agreement (it drives the next collection). Then commit the counts
and the list, and remove `GEN3_ONLY_RULES` from `tests/unit/scripts/test_rules_catalogue.py`, so
that its test compares the whole list.

## Stage 6 — curate and freeze (story 6, story 8)

```powershell
if (-not (Test-Path variable:corpusStart)) { $corpusStart = Run-Start "$gen3\corpus" curated }
$corpus = "$gen3\corpus\$corpusStart-curated"
if (-not (Test-Path variable:freezeStart)) { $freezeStart = Run-Start "$gen3\reports" selection-set }
$freeze = "$gen3\reports\$freezeStart-selection-set"
Run-Logged $corpus "$py -u -m effects build-corpus --records-dir $gen3\records --output $corpus $cards --altered-card-scripts $alteredCards --forge-editions-path ..\forge\forge-gui\res\editions --forge-cards-path ..\forge\forge-gui\res\cardsfolder $tokens --workers 10"
Run-Logged $freeze "$py -u scripts\effect_knowledge_probes\run.py --freeze-probe-set --corpus $corpus $cards $tokens --reports-dir $freeze"
```

The effect predictor's closed subtype and keyword lists, `src/effects/domain/output_vocabularies.py`, are
every subtype and keyword Forge knows, so no step of this run rewrites them. After a Forge move
that adds a type or a keyword, `tests\unit\scripts\test_scan_output_vocabularies.py` fails and
`& $py scripts\scan_output_vocabularies.py --forge ..\forge` rewrites the module. A checkpoint
loads only against the lists it trained on, so the rewrite comes before any training.
`test_layout_vocabularies.py` pins the output widths those lists give (565 subtypes and 203
keywords, a per-entity head of 2,623 columns): when the lists move, set its pinned counts to the
new lists', then commit both files.

Check: the manifest gives, for every tagged rule in every class, share, written and shortfall per
polarity and source, and names the one-sided conditions, the rules whose polarity halves stay
unequal, the unbudgeted rules and the rules left out of a half. The freeze writes
`selection-set-<digest>.json` or exits 1 naming the component that missed its target.

Before stage 7, rerun the trunk measurement on a gen-3 curated shard and confirm it fits 8 GB.
Set first: `$gen3Shard`, one shard of `$corpus`.

```powershell
if (-not (Test-Path variable:gen3TrunkStart)) { $gen3TrunkStart = Run-Start "$gen3\reports" trunk-step }
$gen3Trunk = "$gen3\reports\$gen3TrunkStart-trunk-step"
Run-Logged $gen3Trunk "$py -u scripts\measure_trunk_step.py --shard $gen3Shard --batch-size 32 --output $gen3Trunk\trunk-step.json"
```

## Stage 7 — train (story 7)

The block sets stage 6's corpus and selection set again, so it also runs in a fresh session (a
resume after a reboot) without pasting stage 6, whose block would rerun `build-corpus`.

```powershell
if (-not (Test-Path variable:corpusStart)) { $corpusStart = Run-Start "$gen3\corpus" curated }
$corpus = "$gen3\corpus\$corpusStart-curated"
if (-not (Test-Path variable:freezeStart)) { $freezeStart = Run-Start "$gen3\reports" selection-set }
$freeze = "$gen3\reports\$freezeStart-selection-set"
# The prepared control score, kept for every start of a training run on this corpus.
$controlCache = "$gen3\cache\$corpusStart-curated"
$trainFlags = "--corpus $corpus $cards --altered-card-scripts $alteredCards $tokens --reports-dir $freeze --control-score-cache $controlCache"
if (-not (Test-Path variable:trainStart)) { $trainStart = Run-Start "$models\effect-model" rule-mask-hard }
$train = "$models\effect-model\$trainStart-rule-mask-hard"
Run-Logged $train "$py -u -m effects train-effect-model $trainFlags --model-output $train --rule-mask hard"
```

A stopped run (Ctrl-C, a crash, a reboot) resumes from its last `resume.pt`, at the start of the
epoch it was in, with the same command and `--resume`:

```powershell
Run-Logged $train "$py -u -m effects train-effect-model $trainFlags --model-output $train --rule-mask hard --resume"
```

Follow it from a second window, its timestamped lines and any error only:

```powershell
Get-Content "$train\console.log" -Wait -Tail 40 | Where-Object { $_ -match '^\d\d:\d\d:\d\d ' -or $_ -match 'Traceback|Error' }
```

Before the first epoch, a start checks the corpus against its manifest: every listed shard is on
disk and no other, and a sample of each stratum's shards has the record counts the manifest gives.
It then prepares the control score, both validation strata's selection halves, each stratum in a
process of its own, logging its progress once a minute. Preparing takes most of an hour.
`--control-score-cache` keeps what it prepared under `$controlCache`, and a later start whose key
matches loads it instead:

- the key is `PREPARATION_VERSION`, the selection set, and the settings preparation reads
  (`--rule-mask`, `--keyword-expand-p`, `--context-dropout`, `--e-dim` and the like; not the seed,
  the epochs, the learning rate or the encoder's size);
- a resume, and a new run on the same corpus with other training settings or other model code,
  load the kept one; a `--rule-mask soft` run prepares one of its own, once;
- a change to the preparation code bumps `PREPARATION_VERSION` (`test_control_workers.py` fails
  until it does); every start then prepares again, and keeping the new one deletes the old;
- `$controlCache` may be deleted at any time; the next start prepares it again.

Check: the first start logs `Control score: kept in …`, a later start `Control score: loaded from …`
within minutes of its first line. A later start logging `none kept … preparing it` has another key.

Check: each epoch line prints both strata's four components and the control score; the best epoch
saves encoder, trunk and heads together; `resume-best.pt` follows it. A soft-mask run is tried only if
a comparison shows the hard mask costs the other outputs. A `--relation-values off` run is scored on
the anthem probe and the combat grids beside the default. Each such run is a run of its own, in its
own directory under `$models\effect-model\`, its slug naming the one setting it varies, and passes
`$trainFlags` with its own `--model-output`.

## Stage 8 — report

The ability cache and the reports computed from a checkpoint take the name of the checkpoint's
run, its start date included, so they need no date of their own.

```powershell
$ckpt   = "$train\latest.pt"
$cache  = "$gen3\cache\$(Split-Path -Leaf $train)"
$report = "$gen3\reports\$(Split-Path -Leaf $train)"
Run-Logged $cache  "$py -u -m effects encode-abilities --checkpoint $ckpt $cards --altered-card-scripts $alteredCards $tokens --output-root $cache"
Run-Logged "$report-evaluation" "$py -u -m effects evaluate-effect-model --checkpoint $ckpt $cards --altered-card-scripts $alteredCards $tokens --corpus $corpus --abilities-root $cache --winnability-labels $gen3\inputs\winnability-labels.txt --reports-dir $freeze --output $report-evaluation"
Run-Logged $report "$py -u scripts\effect_knowledge_probes\run.py --checkpoint $ckpt --corpus $corpus $cards $tokens --abilities-root $cache --probe-set-dir $freeze --reports-dir $gen3\reports --output $report"
```

`evaluate-effect-model`'s decodability check reads a per-card win-rate table, which `--winnability-labels`
names and which has no default. No stage here writes one, so the command above names a path under
`$gen3\inputs` where none exists and the check reports itself skipped (`no win-rate table at …`).
Put a table at that path to run the check; the run reads nothing from another module's tree.

Check: the scorecard reports every probe and the rule tests on the reporting half. Results go into the
gen-3 record's Result section only.
