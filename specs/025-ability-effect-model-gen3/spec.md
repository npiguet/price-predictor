# Feature Specification: Ability effect model — generation 3

**Feature Branch**: `025-ability-effect-model-gen3`
**Created**: 2026-10-31
**Status**: Draft
**Input**: User description: "A new feature based on specs/2026-10-30-ability-effect-model-gen3.md"

Derived from the root spec [`../2026-10-30-ability-effect-model-gen3.md`](../2026-10-30-ability-effect-model-gen3.md)
(the root spec), which is authoritative for every contract below and is cited as "root § N.M".
That root spec amends the base spec [`../2026-09-05-ability-effect-model.md`](../2026-09-05-ability-effect-model.md)
(implemented by [`../023-ability-effect-model/`](../023-ability-effect-model/spec.md)), the gen-2 spec
[`../2026-10-06-ability-effect-model-gen2.md`](../2026-10-06-ability-effect-model-gen2.md) (implemented by
[`../024-ability-effect-model-gen2/`](../024-ability-effect-model-gen2/spec.md)), and the record-schema
contract [`../023-ability-effect-model/contracts/record-schema.md`](../023-ability-effect-model/contracts/record-schema.md).
Everything this feature does not mention stays as features 023 and 024 built it. Where they
disagree, this feature governs.

Rationale, evidence and the run plan live in
[`../../experiments/2026-10-30-effect-model-gen3-design.md`](../../experiments/2026-10-30-effect-model-gen3-design.md)
(the gen-3 record). The rules catalogue lives in [`../../rules/`](../../rules/README.md); its file
formats are specified in `rules/README.md`, and `rules/gen3-fields.json` (rendered as
`rules/GEN3-FIELDS.md`) is the list of record for every new input, output, extension, planned item
and fix this feature names by id (`in.*`, `out.*`, `ext.*`, `planned.*`, `fix.*`). Where that file
disagrees with the root spec, the root spec governs.

Generations:

| gen | what |
|---|---|
| gen-1 | the checkpoint of run `09.17f`, trained under feature 023 |
| gen-2 | the arms of the gen-2 sweep, trained under feature 024 |
| gen-3 | this feature: a corpus collected from scratch under a new record-schema version, indexed and balanced rule by rule, and a 256-wide model with a relation-aware trunk, selected by probes and rule tests |

State on master when this feature starts (the gen-3 record's Result):

- The catalogue's split, triage, scenarios and their verification against the rules text and card
  scripts are done for all 410 units (root § 4.1–§ 4.3). No scenario has been checked against Forge.
- The heads pass (`rules/heads/`), `rules/MODEL-FIELDS.md` and the merged `rules/gen3-fields.json`
  exist (root § 7). The map has not been rerun against master's current targets.
- Gen-2's collector, curation, target and probe defects are fixed on master.
- No detector, directed fork, gen-3 record, gen-3 corpus or gen-3 checkpoint exists.

## Clarifications

### Session 2026-10-31

- Q: Root § 6 says an operation is available once it is built. Which of the seven fork operations
  does this feature build? → A: All seven (FR-011): change power or toughness, add or remove a
  keyword, change a colour or type, add or remove counters, tap or untap, change a life total,
  replace one card with another, the damage-step probe's keyword removal reused. Every classified
  scenario variant then has its operation, and `match-outcomes` refuses only a rule with no detector or no
  classified scenario variant (FR-014). Session 2026-11-02 adds three more, below.
- Q: Root § 6 says a directed fork "plays on". How far does it play before it stops? → A: To the
  end of the current turn, then the fork is discarded (FR-010). Interventional forks resolve the
  stack and stop, so playing a fork on is new; the fork's copy carries the live game's delayed
  triggers and end-of-turn effects.
- Q: How does a rule's share divide between its `fires` records and its near misses? → A:
  Equally. Each polarity draws half the rule's share, a short half repeats up to the reuse cap, the
  manifest names a rule whose halves stay unequal, and `other` records count toward the rule without a half
  of their own (FR-054a).
- Q: What happens to a rule whose confirmed Forge departure is accepted? → A: The scenario's
  expected outcome is rewritten to Forge's behaviour, and the rule returns to the rule tests,
  scored against Forge's outcome. A patched departure returns the rule unchanged. Only a confirmed
  departure that is neither patched nor accepted excludes the rule (FR-005, FR-071).
- Q: What does a stratum score do when one of its four components has nothing to score? → A: That
  never happens by design: the validation strata are curated balanced, and every component of both
  strata meets a precision target; curation fails when it cannot. Training does not check for it
  on each run; if it meets an empty component anyway, it fails (FR-068a–FR-068c).
- Q: What does "balanced" require of the validation strata? → A: All four: the training stratum's
  rule mix, every rule's test records of both polarities in both strata, polarity-balanced rule
  tests, and probe types and grid cells of comparable size (FR-068a).
- Q: How is each component's minimum size set? → A: From a precision target: each item's rescaled
  standard error at most 0.1, each component's at most 0.05, computed from labels alone at freeze
  time; items that miss it are left out and reported (FR-068b).
- Q: Who makes a directed fork's decisions after the one-fact change, given the live game has not
  made them yet? → A: Each player keeps its live controller (Forge AI or random player) and decides
  afresh, as interventional forks do; every fork is kept, whether or not its decisions match the
  live game's (FR-010).
- Q: Does the rule mask treat directed-fork records as natural records or as copies drawn for
  their rule? → A: As natural records: they carry no drawn rule, and their natural copies train every
  output at full weight under both masks; their aim only excludes them from the rule tests
  (FR-061).
- Q: Does a tagged rule whose map verdict is not `trained` get a share of the class budget? → A:
  No. Only rules the map marks `trained` are budgeted and divide the class budget; the others are
  counted, keep their natural share, and are named as unbudgeted in the manifest (FR-054, FR-060).
- Q: How does `build-corpus` sample `turn_action` records, which no class of the mixture covers?
  → A: It does not: they are collected but never written to a stratum, and the rules only they
  show get the map verdict `recorded`. The attack-declaration tap is no `turn_action` subkind; it
  becomes `tapped_by_attack` on a real declaration's attackers record, supervising the existing
  `tap_state` output on the anchor (FR-036, FR-037, FR-053, FR-059).
- Q: Where does a directed fork judge that the live board meets a rule's base variant, given
  detectors are Python functions over finished records? → A: In the Java worker, through a
  hand-written board precondition per rule in `forge-connector`, looked up by rule id and kept
  apart from the Python record detector, which tags the fork's records afterwards like any other
  record; `match-outcomes` exits 2 when an enabled rule has no precondition (FR-010, FR-014,
  FR-014a).
- Q: How does a record show it came from a directed fork or from collection aimed at a rule? → A:
  Through a new gen-3 envelope metadata field `aimed_at`, the list of rule ids the record was
  collected for: a directed-fork record sets it to its rule and carries `fork = true`,
  `interventional = false` and `directed = {variant, operation}`; every
  record of a `collect-coverage` or `collect-altered-cards` run sets it, empty where the run names no
  rule; absent means natural; never a model input (FR-009, FR-009a, FR-018).
- Q: Which matching phase boundaries get a directed fork when matches outnumber the per-game
  budget? → A: Each rule forks at most once per game; a matching boundary forks with probability
  `--directed-fork-probability`, drawn from a per-game seed; when several rules match at one
  boundary, the rule with the fewest directed forks so far goes first (FR-010a, FR-012).
- Q: When and from where is "the outputs the map names for a rule" read? → A: Once, by
  `build-corpus`, which resolves every tagged rule's verdict and output list from `rules/heads/`
  into the manifest with the map's content hash; budgets, the rule mask, the rule-test freeze and
  evaluation read only the manifest, and the checkpoint records the hash (FR-060a).
- Q: Do `rule-counts` and the manifest count aimed records apart from natural ones? → A: Yes:
  per rule and polarity, three sources — natural random-player games, natural Forge-AI games, and
  aimed records (carrying `aimed_at`) — in `rule-counts` and in the manifest's per-class counts
  (FR-008, FR-060).

### Session 2026-11-02

- Q: Most non-base scenario variants are classified unclassifiable, chiefly because they add or remove a
  permanent, change a card in a hand, library or graveyard, or differ by a choice, target or timing.
  Which of these do directed forks cover? → A: The first two, through three more operations,
  `remove_permanent`, `add_permanent` and `move_card` (FR-011), each a silent edit of the fork's
  copy (FR-011a). A scenario variant that differs from its base only by a choice, a target or a timing stays
  unclassifiable: no operation makes it. Beside its operation, a scenario variant may force one play in its
  fork (FR-010b) and may ask that its bound records be kept (FR-010c); every other decision in the
  fork stays the player's own. The classification is rerun with the ten operations (FR-003).
- Q: Which rules are enabled for directed forks? → A: 704.5f, and every rule gen-2's counts show
  with fewer than 100 `fires` records, or with no `does_not_fire` record, that has a scenario variant
  classified into an operation (FR-014b).
- Q: What random-player share, and how many coverage rounds? → A: Gen-2's share, unchanged. One
  coverage round beside FR-038's, over every card named in the scenarios of the rules FR-014b
  enables for their counts (FR-038a).
- Q: Are land plays playability candidates? → A: Yes, with verdicts and failed checks; mana
  abilities stay out (FR-033a). The per-turn land limit is a new failed-check identifier,
  `land_play_limit`, not `activation_limit`, which counts one ability's activations (FR-032). The
  random player still leaves land plays to the Forge AI.
- Q: How does the model read the land limit and what raises it? → A: The player carries
  `max_land_plays` (Forge's `getMaxLandPlays()`, null when unlimited) beside
  `this_turn.lands_played` (FR-024), the player slot reads it (FR-044), and the `affects` link
  family runs from a static or floating effect's line to each player it applies to, as it does to
  cards (FR-026a). Rule 305's land-play scenarios are then declared (FR-002a).
- Q: Decision records are most of the T079 pilot's bytes, most of them candidates failing only
  `zone`; how are candidates sampled? → A: In two stages (FR-033b): `--playability-rate` (default
  0.01) before evaluation, then by bucket, so a zone candidate is written at 1 in 10,000, a plain
  one at 1 in 1,000, and a special one whenever stage 1 kept it. One snapshot shared per priority
  stop is rejected: not needed at these rates.

### Session 2026-11-09

- Q: When is each record's board read? → A: Each record describes one moment, and its snapshot is
  the board just before it (root § 8.14, FR-042a–FR-042f). A cost half reads before casting or
  activating, an effect half when its resolution starts, a mana record before the mana ability is
  activated. Responses between casting and resolving have their own records. Dropping records
  where something happened in response is rejected: it would lose every fizzle.
- Q: Where does a stack item's fate go? → A: Not on the cost half. A resolved, fizzled or declined
  item's fate is its effect half's `outcome`; a countered item's is in the countering ability's
  effect half (FR-042b).
- Q: What moves when a spell is cast and when it resolves? → A: Casting moves the card to the stack
  (601.2a); resolving moves it to the graveyard, or onto the battlefield for a permanent spell
  (608.2n, 608.3). An activated or triggered ability moves no card (FR-042a, FR-042b).
- Q: What should a mana record teach? → A: That tapping a source whose ability says "add {G}"
  produces {G}: a `tapped` event for the source and `mana_produced`, on the board before the
  activation (FR-042c). The cost half's `costs.mana_by_color` says what mana paid for a spell; no
  link from a spell to the lands that paid for it is recorded.
- Q: How is a library card an event names described? → A: As it was in the library (FR-042e). "It
  entered tapped" is a `tapped` event (FR-042d).

### Session 2026-11-10

- Q: What happens to a random-player game that names a held-out card? → A: It goes to the
  card-disjoint stratum beside the Forge-AI games; the game-disjoint stratum stays Forge-AI only
  (FR-059). Dropping it is rejected: the random player casts held-out cards the AI never casts, and
  the evaluation's random-player slice is otherwise empty. The held-out coverage round keeps counting
  those games.
- Q: May the strata differ in record composition? → A: No. Every collecting run uses the same three
  decision-sampling rates, the held-out round included, and `build-corpus` gives every stratum the
  training stratum's class mix (FR-059a). The rates stay, because most zone and plain candidates
  teach nothing new.
- Q: How are altered cards collected? → A: In two rounds (FR-058a–FR-058e): an untargeted round over
  every eligible script, played until each altered card has a few games, and a steered round aimed at
  the (rule, polarity) pairs the corpus's own `rule-counts` shows short, whose carriers take a
  scenario variant's `script_edit` or a near-miss shift. Interventions in a steered game force the
  aimed variants' lines first. `--variant-volume` is removed: it never bound on a real corpus.
- Q: Where does a steered altered card's text live? → A: In the altered-card tree, as for every altered card: its
  script file and sidecar are written before any deck holds it and never removed, so its records
  join and the encoder reads its text in training (FR-058b). A scenario's card change reaches the
  script through the scenario variant's `script_edit` (FR-058f).
- Q: Do the card-disjoint stratum's random-player records serve as rule-test records? → A: Yes, as
  any natural record there (FR-071, FR-072 unchanged).

### Session 2026-11-14

- Q: Most directed forks write no record their rule's detector can tag. What may a fork do beyond
  its one board edit? → A: A scenario variant may force one play in its fork: a cast or activation with
  named targets and its cost paid, a "you may" answered, or an attack (FR-010b); and it may ask
  that its bound card's decision candidates and its bound trigger's not-fired evaluations be
  written whatever the samplers say (FR-010c). Every other decision stays the player's own (FR-010).
  A scenario variant pointing the wrong way is inverted: the fork binds the common board and adds the rare
  fact (FR-014a).
- Q: What of a rule no single board edit yields both polarities of? → A: It leaves the list, with its
  own reason (FR-014b).
- Q: May a fork restart the game? → A: No. Every fork ends as a refusal before a restart resolves
  in it (FR-010d).

## User Scenarios & Testing *(mandatory)*

The stories follow the gen-3 record's Future plans. Story 1 runs on the gen-3 records of a pilot
collection, and its counts steer stories 3 and 6. Story 2 changes what is
decided at collection time, so it is complete before the first gen-3 game is collected: the record
schema cannot be applied to records afterwards. Story 4 is built and tested before gen-3's first
training run and needs no gen-3 data. Stories 5 to 8 consume the gen-3 corpus.

### User Story 1 - Count the records that show each rule (Priority: P1)

An operator runs `python -m effects rule-counts --records-dir <gen-3 records>`. Every scenario of
the catalogue has a detector, or a declared reason it has none. The command tags each record with
the rules it shows and prints, per rule, how many records show the rule's effect happening and how
many show its near miss, split between natural records of random-player games, natural records of
games between two Forge AIs, and aimed records (directed forks and coverage or altered-card runs). A
record whose outcome contradicts its scenario's expected outcome is listed for review against
Forge, and a confirmed Forge departure is recorded on its scenario.

**Why this priority**: The per-rule counts decide which rules self-play already covers, which need
directed forks or coverage rounds, and whether the random player needs a larger share. The same
detectors later drive rule budgets, the rule mask and the rule tests, so nothing rule-balanced can
be built before them.

**Independent Test**: Run `rule-counts` on gen-3 records. Check that every scenario's detector
fires on at least one record of its `fires` polarity wherever the corpus holds one, rejects a
hand-built near-miss record, and that the counts file and the printed table agree.

**Acceptance Scenarios**:

1. **Given** a gen-3 corpus and scenario `704.5f-1` (a creature with toughness 0 dies), **When**
   `rule-counts` runs, **Then** a resolution record whose effect half moves a 0-toughness creature
   to the graveyard during the state-based check is tagged `704.5f` with polarity `fires`, a
   resolution that leaves a creature at toughness 1 is tagged with polarity `does_not_fire`, and the
   rule's line reports both counts split by natural random-player games, natural Forge-AI games and
   aimed records.
2. **Given** rule 702.2 (deathtouch), **When** `rule-counts` runs, **Then** combat records with a
   deathtouch creature and the probe forks that strip deathtouch are tagged 702.2 through the combat
   family and the probe keyword.
3. **Given** rule 613 (layer order), whose detector is declared `none`, **When** `rule-counts`
   runs, **Then** the rule is listed with no counts and its declared reason, and no record is tagged
   with it.
4. **Given** a scenario whose detector reads a field the record lacks, **When** `rule-counts`
   runs, **Then** the rule is reported as not countable rather than as zero.
5. **Given** a record its detector tags with a polarity whose observed outcome differs from the
   scenario's expected outcome, **When** `rule-counts` runs, **Then** the record is listed for
   review, by record id and scenario id.
6. **Given** a scenario carrying a confirmed Forge departure, neither patched nor accepted,
   **When** rule tests are frozen (story 8), **Then** that rule has no rule-test records.
7. **Given** a scenario whose confirmed departure is accepted, **When** rule tests are frozen,
   **Then** its expected outcome reads Forge's behaviour and the rule has rule-test records scored
   against it.

---

### User Story 2 - Collect a gen-3 corpus that records what decides each rule (Priority: P2)

An operator rebuilds the fat JAR and runs `match-outcomes --effect-records` (and the coverage and
altered-card collectors) as before. Every record now carries `generation: 3`. A permanent's card slot
lists every live line, its keyword lines included, each static flagged `active`. The snapshot
carries the new facts of `rules/gen3-fields.json`. Combat records snapshot the board before any
damage. A resolution's held effect half takes every death of the state-based check that follows
it. Playability verdicts carry `timing` and `failed_checks` for both players at every priority stop.
Turn-based actions get records, attackers records are anchored to one attacker, and the collector
can count every event it drops.

**Why this priority**: Every new input, output and rule-test record depends on fields that exist
only if the collector writes them. The corpus is collected from scratch and cannot be retrofitted.

**Independent Test**: Run a short pilot with `--count-dropped-events`. Run `validate-corpus` and
`field-coverage` over the shards. Check each acceptance scenario below on records of the pilot.

**Acceptance Scenarios**:

1. **Given** a creature with a static ability, a triggered ability and a replacement effect,
   **When** any record snapshots it, **Then** its card slot lists all three lines with their
   provenance keys, beside its spell and activated abilities, and the static carries `active`.
2. **Given** a creature that lost all abilities, **When** it is snapshotted, **Then** it lists no
   lines.
3. **Given** a permanent that gains flying from another permanent's static, **When** it is
   snapshotted, **Then** the granted line is listed on it.
4. **Given** a creature with ward {2} and one with annihilator 2, **When** they are snapshotted,
   **Then** each carries a keyword line built from its own instance's fragment, value included.
5. **Given** a creature with protection from Goblins, **When** it is snapshotted, **Then** its
   protection line names Goblins, read from the instance.
6. **Given** a combat with first strike, **When** the combat record is written, **Then** its
   snapshot shows no damage marked from that combat, and its shape and assignment are filled.
7. **Given** a burn spell that kills a creature, which triggers a dies ability, **When** the check
   ends, **Then** the death sits in the spell's effect half, the trigger opens its own bracket, and
   the trigger's record holds no death of that check.
8. **Given** a sorcery in hand during the opponent's turn, **When** the collector evaluates
   candidates at a priority stop, **Then** the candidate carries `timing = false`, `can_play =
   false`, and a `casting_speed` entry in `failed_checks`, and both players' candidates are
   evaluated, the player without priority included.
9. **Given** a spell whose `Condition$` segment did not hold, **When** it resolves, **Then** the
   resolution payload's `conditions_met` carries that segment's index with `met = false`.
10. **Given** a draw step, **When** the active player draws, **Then** a `turn_action` record with
    subkind `draw` holds the draw event.
11. **Given** two attackers declared, **When** attackers records are written, **Then** each record
    is anchored to one attacker and lists its legal defenders and whether it must attack; a declared
    anchor without vigilance carries `tapped_by_attack = true`, one with vigilance `false`.
12. **Given** `--count-dropped-events`, **When** the run ends, **Then** the dropped events are
    printed by event type and engine phase, and the pilot report gives the number of
    `mana_produced` events with an empty `mana_by_color`.
13. **Given** a player in their first main phase who has played a land this turn and holds another
    land, **When** the collector evaluates candidates, **Then** the land's candidate carries
    `land_play = true`, `can_play = false` and a `land_play_limit` entry in `failed_checks`, the
    player carries `max_land_plays = 1` and `this_turn.lands_played = 1`, and no mana ability is a
    candidate. **Given** the same player controlling Exploration, **Then** the candidate is playable,
    `max_land_plays = 2`, and an `affects` link runs from Exploration's static line to the player.
14. **Given** a land in the hand of the player without priority, **When** candidates are evaluated,
    **Then** its candidate carries `timing = false` with `whose_turn` and `casting_speed` entries,
    and the random player never plays it.

---

### User Story 3 - Directed forks fill the rules self-play rarely shows (Priority: P3)

An operator names rules in `--directed-fork-rules`. During live games, at each phase boundary,
the Java collector evaluates each named rule's board precondition against the live board. When
the board meets the scenario's base variant, it forks, applies the one-fact change of a contrasting scenario variant through a
fork operation, plays the fork on and records it. The real record and the fork form a minimal
pair from a real game.

**Why this priority**: The per-rule counts of story 1 will show rules self-play rarely or never
reaches. Directed forks are the preferred second source after the corpus itself (root § 5.3).

**Independent Test**: Enable one rule with a built operation, play a few games, and check that
each directed-fork record differs from its real twin by the one fact the operation changed, is
score-checked before the change, and counts against `--directed-forks-per-game`.

**Acceptance Scenarios**:

1. **Given** `--directed-fork-rules 704.5f`, `--directed-fork-probability 1` and a live board where
   a main phase begins with a player holding a castable -2/-2 spell and an opponent controlling
   a 1/1 creature, which the spell would take to toughness 0 or less, **When** the phase boundary
   is reached, **Then** the collector forks, raises the creature's base toughness by 2 to 3
   through "change a creature's power or toughness", plays the fork to the end of the turn,
   writes the fork's records and discards the fork.
2. **Given** a rule in `--directed-fork-rules` whose every contrasting scenario variant is marked
   unclassifiable, or which has no board precondition in `forge-connector`, **When**
   `match-outcomes` starts, **Then** it exits 2 naming the rule.
3. **Given** one scenario variant per fork operation, **When** each is enabled in turn, **Then**
   each of the ten operations produces a fork that differs from its real twin by that one fact.
4. **Given** a fork whose copy already disagrees with the live game's score, **When** it is
   checked, **Then** it is discarded and still counts against the per-game budget.
5. **Given** directed-fork records placed in a validation game, **When** rule tests are frozen,
   **Then** none of them is a rule-test record.
6. **Given** a scenario variant that removes a permanent, adds one, or moves a card between hand, library and
   graveyard, **When** its operation is applied, **Then** the fork's board differs by that card
   alone, no trigger or replacement fires from the edit, and the players' per-turn counts are
   unchanged.

---

### User Story 4 - A relation-aware trunk reads typed links between slots (Priority: P4)

The trunk's attention layer takes, beside the slots, a set of (from slot, to slot, type) triples.
Each relation type adds a learned key vector and a learned value vector, per layer and head,
wherever the two slots meet in attention. With both tables at zero the layer computes exactly what
`nn.TransformerEncoderLayer(norm_first=True)` computes.

**Why this priority**: Every gen-3 checkpoint trains with this trunk, and the inputs of story 5
place most links as relations. It needs no gen-3 data, so its tests are written and pass before
the first training run, and its step time and peak memory are measured on a fixed shard.

**Independent Test**: Run the four layer-property tests of root § 10.5, and time a training step
and measure peak memory on a fixed shard against the 8 GB GPU.

**Acceptance Scenarios**:

1. **Given** a layer with both relation tables at zero and weights copied from an
   `nn.TransformerEncoderLayer`, **When** both run on the same input in fp32, **Then** their
   outputs and gradients match.
2. **Given** a permutation of the slots applied to the slots and the relations together, **When**
   the layer runs, **Then** its outputs are permuted the same way.
3. **Given** a single relation from slot i to slot j, **When** the layer runs, **Then** the output
   at i changes against the relation-free run and the output at j does not.
4. **Given** the toy task of reading a feature of a partner among identical-looking slots, **When**
   a small model trains, **Then** it learns with the relation and stays at chance with the tables
   held at zero.
5. **Given** `--relation-values off`, **When** training runs, **Then** the value tables stay zero
   and receive no update.

---

### User Story 5 - The model reads and predicts what decides each rule (Priority: P5)

The model reads gen-3's new inputs: line flags, command-zone slots for floating effects, delayed
triggers and dungeons, library and exiled-card slots, the 33 new inputs of
`rules/gen3-fields.json`, turn, priority and ownership inputs, the revised keyword flags, all at
width 256. It predicts the 22 new outputs, the extended existing ones, legality outputs supervised
on every candidate entity, and the verdict head's `timing` and failed-check columns. After each
input or output change, the rules-to-fields map is rerun and reports the rules the change made
learnable.

**Why this priority**: A record that shows a rule teaches nothing unless the model reads what
decides it and an output is trained on its outcome (root § 7).

**Independent Test**: Encode a gen-3 pilot's records into model inputs and targets; check each new
input and output on a hand-picked record; rerun the map and check its learnable count against the
previous run.

**Acceptance Scenarios**:

1. **Given** an Aura attached to a creature, **When** the record is encoded, **Then** an
   `attached to` relation runs from the Aura's slot to the creature's, and the gen-2 "card is
   attached" feature is gone.
2. **Given** "creatures can't block this turn" resolved earlier, **When** a later record is
   encoded, **Then** a command-zone card slot carries the effect, its ability slots read the `e` of
   the line that created it, an `affects` relation runs to each affected creature, and its duration
   is one of the three duration values.
3. **Given** a decision record whose candidate targets "target creature", **When** its targets are
   built, **Then** `target_legal` is 1 on every creature in `legal_targets` and 0 on every other
   card and player in the record, and the affected output is not supervised by the record.
4. **Given** a candidate with `timing = false`, **When** its verdict targets are built, **Then** the
   `timing` column is 0 and the `casting_speed` column is 1.
5. **Given** an Ensoul Artifact resolution, **When** targets are built, **Then** `base_pt_delta`
   carries the change of base power and toughness against the previous base.
6. **Given** a game a player lost, **When** `build-corpus` curates its records, **Then** every
   record whose own changes end the game is refused as `game-end`, counted per sampling class in
   the manifest, and no output states the game's end (root § 11.2, § 12.4).
7. **Given** a gen-3 change to the input layout, **When** the map reruns, **Then** it reports the
   rules newly learnable and writes `rules/heads/` lines for the new layout.
8. **Given** a record whose board holds Exploration, **When** it is encoded, **Then** the player
   slot reads `max_land_plays` beside the lands played this turn, and an `affects` relation runs
   from Exploration's static line to its controller's player slot.

---

### User Story 6 - Curate a corpus balanced rule by rule (Priority: P6)

An operator runs `build-corpus` over the gen-3 records. Within each sampling class, each rule
tagged on the class's records gets a share, half for the records where it fires and half for its
near misses, and the build adds copies of a rule's records until each half is reached, within the
reuse cap and the text cap. Each added copy carries the rule it was drawn for. Turn and step
conditions are balanced met against unmet. Rare protection qualities get examples from
rule-labelled copies, altered-card scripts and interventional forks. The manifest records per-rule
counts, budgets, shortfalls per polarity, the conditions seen met only or unmet only, and the
rules whose polarity halves stay unequal.

**Why this priority**: The rule balance is gen-3's goal, and the trainer refuses a corpus without
per-rule counts.

**Independent Test**: Build a corpus from a pilot's records and read the manifest: every tagged
rule has its share, written count and shortfall per class; added copies carry a rule; natural
copies carry none.

**Acceptance Scenarios**:

1. **Given** a class whose records carry 40 tagged rules the map marks `trained` and a class budget of 400,000, **When**
   `build-corpus` runs, **Then** each rule's share is 10,000 records in that class, and a rule with
   2,000 natural records, 1,000 of each polarity, and a reuse cap of 4 is written up to 8,000 times
   with a shortfall of 2,000.
2. **Given** a record tagged with two rules, **When** an added copy is drawn, **Then** it is drawn
   for the rule further below its share and carries that rule.
3. **Given** a record acting through a line with "activate only during your turn", **When**
   signatures are built, **Then** whether the condition held is part of its outcome signature, met
   and unmet draw equal budgets, and a condition seen on one side only is named in the manifest.
4. **Given** a permanent spell's resolution record, **When** `build-corpus` runs, **Then** the
   record survives, keyed to the permanent's card.
5. **Given** a decision record whose candidate key is unjoinable, **When** `build-corpus` runs,
   **Then** it is refused as `unjoinable-key`.
6. **Given** a records set holding a gen-2 record, **When** `build-corpus` starts, **Then** it
   exits 1.
7. **Given** the class of scenario 1 and a rule with 1,600 `fires` and 400 `does_not_fire` records
   and a reuse cap of 4, **When** `build-corpus` runs, **Then** each polarity's half is 5,000,
   `fires` is written 5,000 times, `does_not_fire` 1,600 times, the shortfall is 3,400, and the
   manifest names the rule as one whose halves stay unequal in that class.
8. **Given** a records set holding `turn_action` records, **When** `build-corpus` runs, **Then**
   none of them is written to any stratum, and the manifest counts them by subkind.

---

### User Story 7 - Train with the rule mask, one loss scale and averaged weights (Priority: P7)

An operator runs `train-effect-model --corpus <gen-3 dataset>`. An added copy trains only the
outputs the map names for its rule (hard mask), or every output with the rest down-weighted (soft
mask). Every field's loss is divided by its constant-prediction loss, floored at
`--deviance-floor`. Counts and amounts use a negative binomial. Validation, stopping and saving
read an exponential moving average of the weights.

**Why this priority**: Without the mask, an added copy drawn for one rule repeats every other
output it carries and distorts them; without one scale, a few large fields dominate the loss.

**Independent Test**: Train a few epochs on a small curated gen-3 corpus under each mask mode and
check the mask, the scaled losses, the averaged weights and resume behaviour on a fixture.

**Acceptance Scenarios**:

1. **Given** `--rule-mask hard` and an added copy drawn for 702.2, **When** its loss is computed,
   **Then** only the outputs the map names for 702.2, plus the affected output on the rule's own
   entities, contribute.
2. **Given** `--rule-mask soft`, a record with natural share 1 written 4 times, **When** its
   copies' losses are computed, **Then** outputs other than those of its drawn rules weigh 1/4 on
   each copy, and its drawn rules' outputs weigh 1 on every copy.
3. **Given** a field whose constant-prediction loss is 0.01 nats, **When** its loss is scaled,
   **Then** it is divided by 0.04.
4. **Given** an epoch that ends before warmup does, **When** it is validated, **Then** it uses the
   current weights, is not a best candidate and does not count toward `--patience`.
5. **Given** a resume with a different `--rule-mask`, **When** it starts, **Then** it is refused.

---

### User Story 8 - Select checkpoints by probes and rule tests (Priority: P8)

Each epoch, each validation stratum gets a score from four equally weighted components: the
knowledge probes, the three grids, the rule tests and the mean explained deviance over fields. The
control score mixes the two strata by `--stratum-weight`. The run keeps the epoch with the best
control score, and patience counts epochs without a new best. Probe sets and rule tests are split
by game into a selection half and a reporting half. New probes cover turn and step conditions,
anthems, multi-blocker combats, every protection quality, activated "any target" damage, two
ablations and target legality.

**Why this priority**: Gen-2's validation loss was too noisy to stop on and disagreed with the
probes about the best epoch. Gen-3's selection reads what the model is meant to know.

**Independent Test**: Run a short training on a fixture corpus with frozen probe and rule-test
sets; check the per-stratum components printed each epoch, the rescaling, the best-epoch choice
and that the reporting half never enters the control score.

**Acceptance Scenarios**:

1. **Given** probe AUCs, grid errors, rule-test AUCs and explained deviances for both strata,
   **When** the epoch closes, **Then** each component is rescaled (AUC → 2·AUC − 1, R² and
   explained deviance as is, grid → 1 − error ratio), clipped below at −1, the stratum score is
   their mean, and the control score is `W · card-disjoint + (1 − W) · game-disjoint`.
2. **Given** a field whose constant-prediction loss is at or below the floor, **When** the deviance
   component is computed, **Then** the field is left out of the mean.
3. **Given** a rule whose test records in a stratum all have polarity `fires`, **When** the
   stratum's rule-test component is computed, **Then** that rule is left out.
4. **Given** a new best control score, **When** the epoch closes, **Then** encoder, trunk and heads
   are saved together from that epoch and `resume.pt` is copied to `resume-best.pt`.
5. **Given** a probe that selects training records, **When** it is scored, **Then** repeated rows
   of one record are dropped, the probe is reported, and it feeds no stratum score.
6. **Given** the selected checkpoint, **When** the scorecard is written, **Then** probes and rule
   tests are reported per half.
7. **Given** a curated corpus whose game-disjoint selection half holds no rule with test records of
   both polarities, **When** the probe set and rule tests are frozen, **Then** the freeze exits 1
   naming the stratum, the half and the rule-test component.
8. **Given** a half whose rule tests hold three rules with exactly 68 records of each polarity and
   others with fewer, **When** the rule tests are frozen, **Then** the smaller rules are left out
   and named, and the freeze exits 1, because three items at a rescaled standard error of 0.0994
   give the component a standard error near 0.057, above 0.05.
9. **Given** a rule with 400 `fires` and 100 `does_not_fire` test records in a half and r = 2,
   **When** the rule tests are frozen, **Then** 200 `fires` records are kept by a seeded draw.

---

### Edge Cases

- A record shows several rules. It is tagged with each; it counts toward each rule's budget; an
  added copy is drawn for one of them (FR-055).
- A scenario's contrasting variant has polarity `other`. Its records are counted but are not
  rule-test records (FR-072).
- A rule's detector exists but finds no record in either validation stratum. The rule contributes
  nothing to the rule-test component; the frozen set names it as untested (FR-073).
- A detector reads a field the record lacks. The rule is reported as not countable (FR-007).
- A static's condition is reevaluated mid-action. `active` is Forge's answer at snapshot time.
- A face-down permanent. Its card slot carries its real face's lines flagged inactive and face
  state "face down"; nothing of the real face reaches an opponent-facing input other than through
  those inactive lines.
- A trigger reaches the stack during the state-based check and itself causes a death later. That
  later death is outside the check and joins the trigger's own resolution record, not the held
  half.
- A state-based death with no held resolution and no open damage step (for example, a creature
  dying to a -1/-1 counter from an upkeep cost). It reaches no record and the dropped-event count
  counts it.
- A candidate whose failed checks Forge evaluates together (a script restriction bundling phase and
  turn). It reports `script_restriction`, not the individual checks.
- A spell with two targeting clauses. `target_legal` labels the union of the clauses' legal
  targets; per-clause legality is out of scope.
- A permanent with several protection qualities. Each is its own keyword line naming its quality.
- A mutated permanent. Each component card gets a card slot tied by `merged with`, and its lines
  reach the permanent through `line of`.
- An entry of Forge's remembered list that does not outlive its resolution. It is not a relation;
  FR-050 gives the rule that separates lasting entries.
- A banding combat. `in band with` exists as a relation type, but no banding output is trained
  (banding is out of scope).
- An added copy whose rule names an output the record does not carry. Under the hard mask that
  copy trains only the affected output on the rule's tag entities, both roles, where the record
  supervises it, and nothing else.
- A rule whose tagged records carry none of its map outputs (a trigger rule naming a per-entity
  output, which only the trigger's resolution record carries). Its effective outputs are empty: the
  hard mask trains its added copies' affected output alone, and the freeze names it untested in every half.
- A resume across the warmup boundary. The averaged weights start at the warmup's end, and
  `resume.pt` carries the step they started from.
- A tagged rule whose map verdict is `recorded`, `missing` or `planned`. It gets no share and no
  added copy, the manifest names it as unbudgeted with its counts, and it has no rule test, since no
  output is trained on its outcome (FR-054, FR-073).
- A directed fork rule whose precondition never occurs in a game. No fork is taken; the budget is
  unused.
- A rule's precondition holds at many boundaries of one game. The rule forks at most once in that
  game, at a boundary chosen by the per-game draw, or not at all if every draw misses (FR-010a).

## Requirements *(mandatory)*

### Functional Requirements

#### Rules catalogue and review against Forge (root § 4)

- **FR-001**: The catalogue's units, triage and scenarios under `rules/` MUST be reused as they
  stand, in the formats `rules/README.md` specifies, read against the 2026-09-25 edition of the
  Comprehensive Rules. Chapters 8 and 9 stay out of scope.
- **FR-002**: Every scenario MUST declare its detector: the record kind and observable outcome the
  detector looks for, and the near miss its contrasting scenario variant gives; or `none`, with a reason,
  where no record field or event shows the outcome. `rules_catalogue.py validate` MUST fail on a
  scenario with neither.
- **FR-002b**: Each rule's declaration MUST tell its records from every other rule's: no two
  scenarios of different rules may share one declaration (family, record kind and parameters,
  compared in normalised form: each family's defaults filled in, lists sorted, names compared
  without case), and a test over the whole real catalogue MUST fail on one. A near miss MUST be
  counted only where the declaration carries a scoping parameter of its family, one naming which
  sources, stack objects, judged entities or decisions the rule speaks for; a declaration without
  one has no near miss, so "any record of the kind without the fact" is never one. An
  `affordable` rule's near miss is a candidate failing no check but `cost`. A second test over
  the fixtures' and goldens' records MUST list a declaration either of whose polarities tags most of
  its record kind's records unless its rule is the kind's own general fact, and two scenarios of different rules,
  not linked by `same_as`, tagging the same `fires` and near-miss records. A scenario stating
  the same observable fact as another (a restatement, a redundant-instances rule, a general rule
  one mechanism shows) MUST declare `{"same_as": scenario id or [ids], "reason": …}`, a list naming the scenarios whose
  union it states: it tags nothing, its rules are counted once, under the named scenarios' rules,
  and `rule-counts` lists it under them. A rule whose own condition the record cannot show, or that
  no family parameter tells apart, MUST declare `none` with its reason. The blocking and targeting
  rules name the rule that excludes an entity (`legality_membership`'s `restriction`, decided by
  `rule_outcomes.blocking_restrictions` and `targeting_restrictions`); the timing rules narrow the
  candidates by kind, card type, keyword, designation or sorcery speed (`verdict_bit`); a clause
  with a legal object but fewer than it must name is `verdict_bit`'s `min_targets` with
  `some_legal_target`, and a cost's action a replacement modified is `rewrite_event`'s
  `caused_with_empty_stack`, which reads an event naming a cause while the stack is empty: it also catches
  every other event a cause makes off the stack (a special action, a mana ability's effects, an
  ability resolved without the stack) and misses a cost paid while the stack holds something, so a
  declaration keeps to a cost's action through its other parameters.
- **FR-002c**: Building the detector index (`DetectorIndex.of`) MUST refuse, naming the scenario, a
  record kind outside its family's `kinds`, a parameter its family does not declare and a value the
  family cannot read. A declaration asking
  its record kind for an event the collector never writes on that kind (the per-kind table
  `rule_detectors.emittable_events`, kept by the event's connector source: a combat record may
  carry `replacement_applied`, a turn-action record the events of its six actions), or asking a
  resolution acting through a line for the game's end (filed in the game-end record), MUST be set
  aside as untaggable with its reason: it tags nothing and `rule-counts` lists it. On a degraded
  worker's record, a missing event only the engine hooks build MUST read as unknown: neither an
  absence's `fires` polarity nor a near miss; a forced resolution's fork forwards the hook events, so
  its missing event reads as real. A trigger's `origin` and `destination` compare as zone sets
  without case: a script's comma list holds a declared zone, and its `Any` holds a zone of
  ordinary play.
- **FR-002a**: Rule 305's land-play scenarios MUST declare detectors over land-play candidates
  (FR-033a): the land-play limit through the `land_play_limit` check, and the turn and timing
  restrictions on candidates with `land_play = true`.
- **FR-003**: Every non-base scenario variant's `delta` MUST be classified into exactly one of the ten fork
  operations of root § 6, or marked unclassifiable with a reason. `validate` MUST check the
  classification's enum. A scenario variant that differs by a choice, a target or a timing is
  unclassifiable.
- **FR-004**: A record whose detector-assigned polarity's observed outcome differs from its
  scenario's `expected` MUST be listed for review, by record id and scenario id. The review
  rereads the rule, the card scripts and the record, and corrects the scenario where it was wrong.
- **FR-005**: A disagreement that survives review MUST be recordable on the scenario as a suspected
  Forge departure, and a confirmed one as a confirmed departure, accepted or awaiting a patch on the
  `effect-record-hooks` branch. A rule with a confirmed, unpatched, unaccepted departure MUST have
  no rule-test records (FR-071). Accepting a departure MUST rewrite the scenario's expected outcome
  to Forge's behaviour, keeping the departure recorded on the scenario as accepted; the rule then
  returns to the rule tests, scored against Forge's outcome. A patched departure returns the rule
  with its expected outcome unchanged.

#### Detectors and per-rule counts (root § 5)

- **FR-006**: A detector MUST take one record and return the rules it shows, each with a polarity
  (`fires`, `does_not_fire`, `other`) and its entities in two roles, as research R1 defines them:
  condition entities, what the rule's condition reads, and outcome entities, where its outcome
  falls. A tag whose outcome is an absence (an `absent` declaration's `fires` polarity, a scoped
  `does_not_fire` with no such event) MUST name as its outcome entities where the outcome would
  have fallen: the acting clause's targets as the effect half's refs block holds them, else its
  controller. A `trigger` record's tags MUST name no outcome entity. Merging a rule's scenarios
  MUST union each role separately. The same tags MUST feed the per-rule counts, the rule budgets
  (FR-054), the rule mask (FR-061) and the rule tests (FR-073).
- **FR-007**: Detectors MUST run over gen-3 records. A detector that needs a field the record
  lacks MUST report the rule as not countable, never as zero.
- **FR-008**: `python -m effects rule-counts --records-dir DIR --output PATH [--cards-folder DIR …]
  --altered-card-scripts DIR [--rules-dir DIR] [--workers N]` (`--cards-folder`, `--altered-card-scripts` and `--rules-dir` for the sidecars and
  catalogue the detectors read, the converted trees and `rules` by default, an empty `--altered-card-scripts` reading none; `--cards-folder`
  repeatable, as on `build-corpus`; `--workers` the parallel shard readers) MUST count, per
  rule, the records of each polarity, split into four sources: natural records of random-player
  games, natural records of games between two Forge AIs, aimed records (those carrying
  `aimed_at`, FR-009a, whatever their game), and fork records (a damage-step probe's, an
  intervention's or a protection fork's, by `origin`, whatever their game and `aimed_at`). It MUST write them to `--output` and print them. It reads gen-3 records only and refuses a set
  of an older generation with exit 1. Beside the counts it MUST list the rules a
  taggable declaration speaks for that no record tags (`declared_zero`), the untaggable scenarios
  with their reasons (FR-002c) and the `same_as` scenarios with the scenarios and rules they are
  counted under (FR-002b): no declared rule is left out silently. A gen-3 game whose shard holds no
  game-end marker (a cut game, which `build-corpus` drops, FR-060b) MUST count toward no rule, and
  the counts file and the report MUST say how many such games were left out (`cut_games`).
- **FR-009**: Records from directed forks and from collection aimed at a rule MUST be identifiable
  as such in every downstream reader, from the record alone, so they never become rule-test records
  wherever their game is placed. A record is aimed when it carries the envelope field `aimed_at`
  (FR-009a), whatever its value; a record without it is natural.
- **FR-009a**: `aimed_at` is a gen-3 envelope field holding the list of rule ids a record was
  collected for. Collection aimed at a rule is every record of a `collect-coverage` or
  `collect-altered-cards` run, and every directed-fork record. A `collect-coverage` or
  `collect-altered-cards` record MUST carry `aimed_at`, listing the rules its run names through
  `--directed-fork-rules` and empty where it names none. A directed-fork record MUST carry
  `aimed_at` set to the rules of its registration (FR-010a), `fork = true`, `interventional = false`, `directed =
  {variant, operation}` (the scenario variant label and the fork operation applied); its
  `mirror_of` is `null`, since a phase boundary leaves no live record open. A
  `match-outcomes` record outside a directed fork MUST NOT carry `aimed_at`. `aimed_at` and
  `directed` are collection metadata and never reach the model.

#### Directed forks (root § 6)

- **FR-010**: A directed fork MUST wait for a live board that meets an enabled rule's base variant,
  as the rule's board precondition (FR-014a) judges it, at a phase boundary; fork the game; apply one
  contrasting scenario variant's change through its classified operation; and play the fork on to the end
  of the current turn, recording it. The decisions that produced the forked board are the live
  game's. From the fork on, each player keeps its live controller (Forge AI or random player) and
  decides afresh, as interventional forks do, but for the one play its scenario variant may force
  (FR-010b). A fork is kept whether or not its decisions match
  the ones the live game goes on to make; its records carry the decisions it made and are tagged
  by detectors like any other record. The fork is then discarded and the live game continues
  unchanged. The fork's copy of the game MUST carry the live game's pending delayed triggers and
  end-of-turn effects, so a fork played to the end of the turn resolves them as the live game
  would. Interventional forks resolve the stack and stop; only directed forks and the
  interventional forks of FR-058 are played on to the end of the turn.
- **FR-010a**: Each enabled rule MUST take at most one directed fork per game. At a phase boundary
  where a rule's board precondition holds and the rule has not forked in this game, the fork MUST
  be taken with the rule's own probability (the worker property `effect.directed.probability.<rule>`,
  else `--directed-fork-probability`; a rule at 0 never forks), drawn from a generator seeded per
  game. The rules MUST be considered in descending order of probability, ties broken by their
  order in `--directed-fork-rules`, so the per-game budget goes first to the rule that needs it
  most; each fork taken, kept or discarded, counts against `--directed-forks-per-game`, and no fork
  is taken once the budget is spent. Rules sharing a board, a binding and an edit MUST be one
  registration, drawn, budgeted and forked once a game: it is considered at the place of its first
  listed rule, at the largest probability among its listed rules, and its fork's records name all
  its rules. Each worker MUST keep and print a per-rule tally (matched, drawn, budget-blocked,
  taken, kept, precondition throws; `contracts/cli.md` § Match worker stop protocol), a
  registration's counts under each of its rules.
- **FR-010b**: A directed rule's scenario variant MAY name one play its fork forces, made by a player the
  binding names: a cast or activation of a line of a bound source (chosen by API type, keyword or a
  test of the rule's own: the card's spell, its bestow cast, an activated ability whose cost
  sacrifices another permanent), at the actor's first priority in the fork's own step where the
  rules let it be played with its named targets, its targets named by binding role clause by clause
  (a clause left unnamed drawn from its legal targets by the fork's own random stream), X drawn, its
  cost paid through the engine's own payment with the player's choices; a "you may" asked by a named
  line of a bound source (by default its triggered abilities) answered yes or no, whenever the turn
  asks it; or an attack by a bound creature at a bound player or permanent in the turn's
  declare-attackers step, added to the player's own declaration. A modal
  line (a charm) is no line a forced play makes: the engine's cast asks its modes afresh, so its
  forced play has no legal line. Any card a play names (its source, a target, a defender),
  whatever the play's kind, may be a card the edit puts on the battlefield, bound on the
  edited copy. The forcing player controller is attached in the fork's copy only. Every other
  decision in the fork stays the player's own (FR-010). A forced play is recorded as a live play is,
  by the fork's own recorders, with no record member marking it forced: a directed fork's records
  may hold a play its player was made to make, and which scenario variants force what is fixed per rule in the
  registry (FR-014a). A fork whose forced play has no legal line or target after the edit, is not
  made by the end of its step (an answer: of the turn), or whose cost is not paid (the AI's own
  check says it cannot pay at the first priority where the rules let the line be played, before any
  payment is tried; or its payment fails) ends as a counted refusal
  (`forced play has no legal line`, `forced play not made`, `forced play cost not paid`) and
  writes nothing. A forced play whose source, line, named target
  or attack the live board lacks is refused before the fork is taken, spending none of
  `--directed-forks-per-game` and leaving the rule's one fork of the game untaken; the refusal is
  counted at each boundary it is found at. What a play names of a card the edit makes (the line
  when that card is the source, a targeting clause, the defender) is checked on the
  edited copy only, and the rest of the play on the live board; when that card is the play's
  source, the whole play is checked on the edited copy only, since without the line nothing of it
  can be checked live.
- **FR-010c**: A directed rule's scenario variant MAY ask that the records of its bound cards be kept. In
  its fork, every decision candidate of a card the scenario variant names (a spell, an activated ability,
  a special action or a land play it hosts) is written whatever `--playability-rate`,
  `--zone-candidate-rate` and `--plain-candidate-rate` draw, and drawn from neither, once per
  (candidate key, failed checks) pair: the first priority stop that reads a pair writes it, and
  later stops reading the same pair write nothing; and every
  not-fired evaluation of a trigger a card the scenario variant names hosts is offered for writing whatever
  the trigger-negative sampler's balance says, and counts toward no mode's balance. Deduplication
  and the per-line cap of not-fired trigger records still apply. Kept records are ordinary records
  of the fork: they count toward `--max-records-per-game` as every fork record does, enter no
  reservoir, and change nothing the live game samples.
- **FR-010d**: No fork (directed, protection, intervention or damage-step probe) MAY resolve a
  restart of the game: a fork whose stack holds an ability with a restart clause (Karn Liberated's)
  ends, before that ability resolves, as the counted refusal `game restart`, writing nothing.
  Forge's restart resets the JVM-wide trigger id counter, which the live game's records and
  trigger comparisons depend on.
- **FR-011**: The fork operations are: change a creature's power or toughness (`pt`); add or
  remove a keyword (`keyword`); change a colour (`colour_type`); add or remove counters
  (`counters`); tap or untap a permanent (`tap`); change a life total (`life`); replace one card
  with another (`replace_card`); take a permanent off the battlefield (`remove_permanent`); put a
  card onto the battlefield (`add_permanent`); move a card between hand, library and graveyard,
  change which card sits in one of them, or empty a library (`move_card`). The existing damage-step probe is the
  "remove a keyword" operation. This feature MUST build all ten operations, the existing one
  reused, so every classified scenario variant has its operation; a scenario variant marked unclassifiable (FR-003)
  has none. No operation forces a choice, a target or a timing on a player; the one play a
  scenario variant may force beside its operation is FR-010b's.
- **FR-011a**: Each operation MUST edit the fork's copy without the event the change would raise in
  a game. `remove_permanent` removes the permanent from combat, unattaches what is attached to it
  and what it is attached to, and puts it in no zone: no leaves-the-battlefield trigger, no
  graveyard. `add_permanent` puts a new card from the card database onto the battlefield under the
  scenario variant's controller, tapped, summoning-sick and with counters as the scenario variant states: no enters
  trigger, no replacement. `move_card` moves a card between hand, library (at a stated position) and
  graveyard, replaces the card at a position of one of them with a new card from the database, or
  puts every card of a library in no zone: no draw, discard, mill or exile event. The players' per-turn counts stay as the live game left them.
  Every operation ends with the engine's static-ability check.
- **FR-012**: `match-outcomes`, and `collect-altered-cards`, MUST take `--directed-fork-rules LIST`
  (default none), `--directed-forks-per-game N` (default 2), a budget of its own beside the
  existing fork budgets, and `--directed-fork-probability P` (default 0.25, in (0, 1]), the chance
  that a matching boundary forks (FR-010a). A discarded fork still counts against the budget.
  `collect-coverage` MUST take `--directed-fork-rules` as a label only: it runs no directed fork,
  and the listed rules go to every record's `aimed_at` (FR-009a).
- **FR-013**: Every directed fork MUST be score-checked against the live game before any change, as
  the base spec's forks are.
- **FR-014**: `match-outcomes` (exit 2) and `collect-altered-cards` (exit 1, as its other flag refusals) MUST refuse before any worker starts when a rule in `--directed-fork-rules` has no
  detector, no board precondition, or none of its contrasting scenario variants is classified into an
  operation. A rule none of whose scenarios declares a taggable detector (each one `none`,
  `same_as`, or reading an event its record kind never lists) has no detector.
- **FR-014a**: A rule's board precondition MUST be a hand-written Java predicate over the live
  game state in `forge-connector`, registered by rule id, judging whether the board meets the
  scenario's base variant. It is separate from the rule's Python record detector (FR-006) and
  exists only for rules enabled for directed forks. It decides only when to fork: the fork's
  records are tagged afterwards by the Python detectors like any other record, so counts, budgets,
  the mask and rule tests read detector tags alone. The JVM makes no call to Python during a game.
  A rule's registered scenario variant makes the polarity its counts lack (FR-014b). Where that polarity needs a
  rare fact, the registered scenario's base is the common board and its scenario variant adds the fact
  (Felidar Sovereign's controller below 40 life, set to 40); a scenario variant taking the rare fact away
  would record the polarity the live games already show. Where the rare polarity also needs a play Forge's
  AI does not make, the scenario variant forces it (FR-010b): 119.7 adds Leyline of Punishment and forces
  Tree of Redemption's activation; 111.10v adds a land and forces the Mutagen token's activation;
  702.103e puts Skulking Ghost in the place of the battlefield's one creature and forces the
  bestowed cast, which the Ghost's sacrifice leaves with an illegal target; 118.12b adds Elfhame
  Sanctuary at an upkeep and answers its "you may search" yes. The polarity a fork makes is what the
  detectors tag its records, not its scenario variant's polarity label: 205.1a and 111.10p register a
  scenario variant of polarity `other` whose forced cast makes the `fires` polarity.
- **FR-014b**: Board preconditions MUST be registered for 704.5f and 702.98a, listed whatever their
  counts (702.98a's few `does_not_fire` records being one creature in one game; the listing does not set a
  rule's probability, which follows its counts under the directed-fork probability rule), and for every rule that gen-2's
  per-rule counts (`rule-counts` over the gen-2 shards; the part the list is decided from is checked
  in as `rules/directed-fork-counts.json`) show with fewer than 100 `fires` records
  over the natural sources (`forge_ai`, `random_player`; `aimed` and `fork` records are left out), or
  with no `does_not_fire` record there, and that has a non-base scenario variant classified
  into an operation after the rerun of FR-003, except the rules of `NOT_DIRECTED`: 104.2a, 500.11,
  701.12d and 702.62d, whose forks no detector can tell from their live games; 121.4, 122.1g,
  703.4m and 701.42c, which restate 704.5b, 704.5v, 510.2 and 701.42b (704.5b and 510.2 listed in
  their place, 704.5v and 701.42b left out for their own reasons); 702.19e, whose lacking polarity
  702.19f's fork writes;
  505.5, 614.10a, 701.24f and 702.105b, whose fact the record cannot show; 122.1h, whose
  rewrite record names no replacing effect for the replacement Forge builds at runtime from the
  finality counter; 104.4c, whose GameDrawn draw no record shows; 701.10c, 701.11c and 712.4c,
  whose scenarios declare no detector; 701.40c and 701.40d, whose scenario variant replaces a face-down
  permanent, which `replace_card` refuses; 115.7a, whose point needs a spell cast after the
  boundary; 712.16, whose point no sealed pool holds the cards for; and the rules no single board
  edit yields the lacking polarity of: 104.6 (a game restart, which every fork refuses, FR-010d),
  400.6, 704.7, 702.35a and 118.11 (a replacement met and not applied, which no hook reports;
  118.11's scenario variant records the polarity its counts hold), 122.1d (a stun counter's replacement, which
  applies to every untap it meets), 701.24g
  (no near miss declared), 702.167a (a craft returning nothing), 111.10n (a Sorcerer Role's
  static giving no boost, which no forced play makes either), 704.5v and 707.10d (a play made in
  response), 730.2g (a sequence of plays), 712.11d (its scenario variant removes the candidate read),
  701.12h (a scenario variant of polarity `other` alone), 701.42b (a token partner, which no operation
  makes), and 119.8, 702.62c, 702.70b, 702.85a, 702.102c and 702.154a (a fact the record cannot
  show; 702.70b's poisonous trigger names no line of the keyword's own) (`directed-rules` names
  each with its reason). The list is checked in
  as `rules/directed-fork-rules.txt`, one rule id per line, 49 rules in unit order, and is what
  the full collection passes to
  `--directed-fork-rules`; `directed-rules` over the gen-2 counts writes it unchanged. Every
  listed rule passes the startup check (FR-014). Three listed rules bind only in a steered
  `collect-altered-cards` round, whose decks hold their scenarios' cards, never in a `match-outcomes`
  sealed game: their preconditions need a card no edition with a Draft booster prints, Ellivere
  of the Wild Court for 111.10p, Hakbal of the Surging Soul for 701.44d, and a "whenever a creature
  connives" card (Glorious Purpose, Iron Monger, Ultron) for 701.50f.

#### Rules-to-fields map (root § 7)

- **FR-015**: The map MUST give every mechanical and legality rule one output verdict (`trained`,
  `recorded`, `missing`, `planned`) and list the deciding facts the model does not read with the
  gen-3 fields that close each gap, in `rules/heads/<unit>.jsonl` as `rules/README.md` specifies.
- **FR-016**: The map MUST be rerun against master's current targets before the first input or
  output change, and after each change to the input layout or output heads. Each rerun MUST report
  the rules that change made learnable, and `gen3-fields` MUST recompute `learnable_after_gen3`.
- **FR-017**: `rules/MODEL-FIELDS.md` MUST be updated with each layout change so the map reads the
  layout as the code builds it.

#### Collection: schema version and envelope (root § 8.1, § 8.13)

- **FR-018**: Every gen-3 record MUST carry the envelope field `generation` with the value `3`.
  `generation` is collection metadata and never reaches the model. The gen-3 envelope also adds
  `aimed_at` and `directed` (FR-009a), and the flag-signature table gains the row "directed fork:
  any kind, `interventional = false`, `fork = true`, `directed` set". A record without it is gen-1 or
  gen-2, told apart as feature 024 specifies.
- **FR-019**: The frozen-schema rule MUST hold within gen-3 only. A field may change meaning or go
  away relative to gen-2. The schema-compatibility tests MUST be re-pinned to the gen-3 schema, and
  the record-schema contract MUST gain a gen-3 section listing the changes of root § 8.13.
- **FR-020**: `build-corpus`, `train-effect-model`, `evaluate-effect-model` and the knowledge
  probes MUST exit 1 on a records set holding a gen-1 or gen-2 record, and so MUST `rule-counts`.

#### Collection: lines of a permanent (root § 8.2, § 8.3)

- **FR-021**: A permanent's card slot MUST list its live triggers, static abilities and
  replacement effects beside its spell and activated abilities, each with its provenance key; so
  MUST the lines an attachment grants, the lines another permanent's static grants it, spliced
  lines, an emblem's lines, and lines as text-changing effects leave them. The lists MUST be
  Forge's live ones, so a creature that lost its abilities lists none.
- **FR-022**: Each listed static MUST carry `active`, Forge's answer to whether its condition holds
  at snapshot time.
- **FR-023**: Every keyword whose fragment Forge's keyword factory produces MUST get a line in its
  card slot from the instance's own fragment, with its value, whether or not it is printed. A trait
  marked `Secondary$ True` MUST be kept, keyed to the keyword line the card prints so the sidecar
  joins it. A protection line MUST be read from the instance's fragment, which names its quality.

#### Collection: snapshot, links and records (root § 8.4–§ 8.12)

- **FR-024**: The snapshot MUST carry the facts `rules/gen3-fields.json` marks `new`, in the
  shapes it gives: per player speed, city's blessing, rad counters, monarch, initiative and the
  per-turn counts of `in.history`, and `max_land_plays` (Forge's `Player.getMaxLandPlays()`, null
  when `getMaxLandPlaysInfinite()` holds) beside `this_turn.lands_played`; global day, night or
  neither; per entity `owner`; per card
  designations, X paid, chosen values, costs paid, history bits, order rank, a face-down card's
  real face, printed loyalty and defense, mana cost symbols; floating effects and pending delayed
  triggers as command-zone objects with their source lines, affected or remembered objects,
  duration and the amount left on a counting-down shield; each player's dungeon and current room;
  each library's top card and every library card the record's events name; the cards exiled with a
  permanent; a mutated permanent's components; the pending event's subject as it last existed; the
  resolving ability's die results and coin flips; and, per static line, the permanents and players
  it affects.
- **FR-025**: The snapshot MUST report a creature's set base power and toughness as its base, and
  its boosts apart from it.
- **FR-026**: Each relation type of root § 10.3 MUST be collected from the Forge source its table
  row names. A link made by an ability MUST be recorded from that ability's line, not from its card.
- **FR-026a**: The `affects` family MUST run from a static line, or a floating effect, to each
  player it applies to (`StaticEffect.getAffectedPlayers`) as well as to each card. A static or
  floating effect that raises land plays (Exploration, "you may play an additional land this
  turn") thereby links to the player whose limit it raises.
- **FR-027**: A combat record's snapshot MUST be taken at the start of the damage step, before any
  damage is dealt. Its shape MUST be read at the first damage event, and its assignment at any point
  of the step.
- **FR-028**: State-based outcomes MUST join the record of the action that left the board in that
  state, replacing the base spec's bracket attribution. A resolution's held effect half MUST take
  every death of the state-based check that follows it, from the check's first pass to its end,
  every pass included. Triggers reach the stack between two passes of the check; such a trigger
  MUST open its own bracket without closing the held half, which is written when the check ends.
  The trigger's own record MUST hold none of the check's deaths.
  A death in a held half stays marked as no clause's doing. A combat damage step's record holds its
  own check.
- **FR-029**: A state-based death with no held resolution and no open damage step MUST reach no
  record and be counted by the dropped-event count.
- **FR-030**: The collector MUST enumerate decision candidates itself (FR-033); the AI's
  playability hook MUST NOT produce decision records, because Forge filters a spell on timing
  before the hook and calls it for the player with priority only. The collector's
  `PlayabilityVerdict` MUST compute `can_play`,
  `affordable` and `has_legal_target` for both players from the rules alone: costs without the AI's
  cost preferences, each targeting clause's candidates against the clause's minimum, a charm by how
  many offered modes have reachable targets. The random player MUST filter its own plays on the same
  verdict.
- **FR-031**: `legal_targets` MUST list every card and player the rules allow as a target of the
  candidate. Each candidate MUST carry `timing` (`canCastTiming`); `can_play` MUST be `canPlay` and
  `canCastTiming` together, and false when a static forbids the play.
- **FR-032**: Each candidate MUST carry `failed_checks`, a list of `{check, responsible_static}`
  over the identifiers `split_second`, `casting_speed`, `whose_turn`, `phase`, `combat`,
  `activation_limit`, `land_play_limit`, `script_condition`, `zone`, `static_prohibition`, `cost`,
  `script_restriction`. `land_play_limit` is a land play once the player's lands played this turn
  have reached `max_land_plays`; `activation_limit` stays the activations of one ability per turn
  or per game. A check Forge evaluates apart from the others MUST be reported under its own
  identifier; `script_restriction` only where Forge evaluates several together. A candidate whose
  `timing` is false MUST carry a `casting_speed` entry. `responsible_static` is set where a static
  decided the check; the candidate's own `responsible_static` keeps its gen-2 meaning.
- **FR-033**: The collector MUST enumerate and evaluate both players' candidates at every
  priority stop, once the state-based check is over, the player without priority included.
- **FR-033a**: Every land a player could play MUST be a candidate of its own, carrying
  `land_play = true` (every other candidate `false`), its verdict Forge's `canPlayLand`:
  `affordable` and `has_legal_target` true, `legal_targets` empty, `timing` false outside its
  player's turn or where the player could not cast a sorcery and the play has no flash, and
  `failed_checks` among `whose_turn` (not its player's turn), `casting_speed` (whenever `timing` is
  false), `zone`, `static_prohibition` (with its static) and `land_play_limit`. Its `ability` is the
  land-play trait, which the sidecar lists in `dropped_keys` as it does a permanent's plain cast.
  Mana abilities MUST NOT be candidates. The random player MUST NOT draw a land-play candidate: land
  plays stay the Forge AI's, as in gen-2.
- **FR-033b**: Decision records MUST be written for a two-stage sample of the enumerated
  candidates, both stages drawn from the game's sampling stream. Stage 1, before evaluation, keeps
  each candidate at `--playability-rate` (default 0.01); a candidate it drops MUST NOT be
  evaluated for the record. Stage 2, after evaluation, keeps a candidate by its bucket, so the
  share of all enumerated candidates written is, per bucket:
  - special, `--playability-rate` (stage 2 keeps every one): a failed `static_prohibition`; or,
    passing `zone`, any failed check other than `cost` and `casting_speed`, a land play's
    `whose_turn` counting with `casting_speed` (rule 305.3 is a land's timing) and
    `script_restriction` on a card another player controls (the activator check) counting with
    them too; or, passing `zone`, a spell or land play whose card is outside the hand, an activated ability whose card is off the battlefield, an alternative cost
    (`SpellAbility.getAlternativeCost()`), a play a may-play static permits
    (`SpellAbility.getMayPlay()`), or a spell or land play with flash only through a static
    (`StaticAbilityCastWithFlash.anyWithFlash`) while its player cannot act at sorcery speed;
  - zone, `--zone-candidate-rate` (default 0.0001): not special, and fails `zone` (whatever else
    it fails, a land on the battlefield's `land_play_limit` included) or fails
    `script_restriction` on a card another player controls;
  - plain, `--plain-candidate-rate` (default 0.001): neither special nor zone.

  Stage 2 keeps a zone or plain candidate with probability its rate divided by
  `--playability-rate`, and draws nothing for a special one. Every collecting command MUST refuse,
  before any game, a rate outside [0, 1] or a candidate rate above `--playability-rate`. The
  random player MUST draw from every enumerated candidate, whether written or not.
- **FR-034**: Every resolution effect half MUST carry `conditions_met`: for each conditional clause
  that resolved in it, a clause carrying any parameter Forge's `SpellAbilityCondition` reads
  (`Condition$`, `ConditionPresent$`, `ConditionPlayerTurn$`, …), `{segment, met}`, keyed as
  `attributed_to` spells the segment; `[]` where none resolved.
- **FR-035**: A prevention that prevented nothing MUST write no note. A probe fork's damage events
  MUST carry their source, recovered from the payload's `assignment_choices`.
- **FR-036**: Turn-based actions MUST get a record of kind `turn_action` with `subkind` one of
  `draw`, `cleanup_discard`, `untap`, `phasing`, `day_night`, `lore_counter`, its payload the
  action's events. `turn_action` records are collected only: `build-corpus` writes none of them to
  any stratum (FR-059), and the rules only they show get the map verdict `recorded` (FR-015).
- **FR-037**: Attackers records MUST be anchored to one attacker, as blockers records are, with
  `anchor_attacker`, `legal_defenders` (the players, planeswalkers and battles it may attack) and
  `must_attack`. Attackers records come from the turn-based declaration of attackers only; no
  what-if attackers record is written. An attackers record whose anchor is declared MUST also carry
  `tapped_by_attack`, whether declaring the attack tapped the anchor, read from the declaration's
  tap events; the collector holds the record open until they arrive. Blockers records MUST carry
  `must_block` per listed creature.
- **FR-038**: `collect-coverage --wording-cards PATH` MUST run a coverage round over the listed
  cards, those with an activated "any target" damage ability.
- **FR-038a**: The full collection MUST run one more coverage round, `collect-coverage
  --wording-cards`, over every card named in the scenarios of the rules FR-014b enables for their
  counts (`rules/coverage-wording-cards.txt`, converted lower-case names). The random player keeps
  gen-2's share of matches.
- **FR-039**: A charm mode cast through Flashback MUST be keyed to a sidecar line. An ability a
  clone gains from the card it copies MUST be keyed to that card's line. An altered card's record key
  MUST name its file under `altered-card-scripts/`.
- **FR-040**: The random player MUST NOT repeat a free activation whose resolution changes nothing.
- **FR-041**: Under `--count-dropped-events` (`match-outcomes`, `collect-coverage`,
  `collect-altered-cards`; default off), the collector MUST count each event that arrives while no
  record is open, by event type and engine phase, and print the counts when the run ends.
- **FR-041b**: At the UNTAP phase boundary the collector MUST NOT write a `continuous` record nor
  force a resolution (no player gets priority in the untap step, 502.4, and the live game has not
  re-applied its statics for the new turn there); `turn_action` records and directed forks still run
  at that boundary.
- **FR-041a**: Every collecting command MUST take `--max-records-per-game N` (default 5000; root
  § 8.12): past the cap the collector writes no further record of that game, counts the records
  withheld, and prints one line naming the game, the turn and the acting card of the most frequent
  withheld record. The cap rides a cap property shared by both CLIs and pinned like the others.
- **FR-042**: `validate-corpus` and `field-coverage` MUST cover every new field of root § 8.13,
  and a field's coverage MUST be checked before any figure computed from that field is published.
  `validate-corpus` MUST also fail a gen-3 window of at least `--min-presence-records` (1000)
  records lacking a kind every game writes (cost and effect halves, trigger, combat, the three
  playability subkinds, the draw step's turn action; decision records only where the run's
  `run.json` records a `playability_rate` above 0), a window whose trigger records of games that
  ended in it hold fewer than `--min-trigger-fired-share` (0.05) positives (watched under 50 such
  records; a gen-3 game has ended when its game-end marker is read, an older game when a record
  holds `player_won` or `player_lost`), a window of at least
  `--min-cost-evidence` gen-3 cost halves none of which meets its effect half (a lone one is
  counted, and the countered ones named), and a window none of whose gen-3 games wrote a game-end
  marker while one of them is followed by a later game of its JVM lifetime; report the gen-3 games
  without a marker (count and share) and the records the markers say the cap withheld as watched
  figures; report an undecodable shard line as a failed finding
  naming the shard and line and read the other shards on; report the decode tally as watched
  figures; read the altered-card tree through `--altered-card-scripts`, failing the keyword-join check on a
  key in a tree it was not given. `field-coverage` MUST give each event parameter a cell of its own
  and list the ones never written.

#### Collection: record moments (root § 8.14)

- **FR-042a**: A spell's cost half MUST take its snapshot before the card moves to the stack (601.2a),
  with the card where it was cast from and its costs unpaid, and an activated ability's cost half
  before its costs are paid. The cost half MUST be written when its costs are paid, with payload
  `{events, costs}`: `events` the cast card's `zone_change` to the stack (`[]` for an activated
  ability), `costs` as in gen-2. It MUST NOT carry `outcome`.
- **FR-042b**: An effect half MUST take its snapshot when its resolution starts, before the first
  clause resolves (a modal half: before its mode's first clause), through a Forge hook at the start
  of `MagicStack.resolveStack`'s resolution. It MUST carry `outcome` (`resolved`, `fizzled`,
  `partially_fizzled`, `declined`); a fizzled or declined spell's effect half MUST hold exactly its
  card's `zone_change` off the stack (608.2b), wherever the card goes; a fizzled or declined
  ability, and a copy of a spell, which ceases to exist with no move (707.10a), writes an effect
  half with `events: []`. A spell's effect half MUST hold its card's `zone_change` off the stack after the resolution's own
  events and before the state-based check's deaths. A copy of a spell or ability writes no cost half. A
  countered stack item MUST write no effect half; the countering clause's effect half MUST hold the
  countered spell's `spell_countered` and its card's move off the stack, or the countered
  activated or triggered ability's `ability_countered`, naming the ability by its line on its host.
- **FR-042c**: A mana record MUST take its snapshot before the mana ability's costs are paid and its
  mana is added, through a Forge hook fired before payment, and MUST carry a `tapped` event for each
  permanent its cost tapped before `mana_produced`. Mana made by a resolving spell or trigger MUST
  NOT write a mana record; its `mana_produced` belongs in that resolution's effect half.
- **FR-042d**: A permanent that enters the battlefield tapped MUST get a `tapped` event after its
  `zone_change`, in the record that moved it.
- **FR-042e**: A library card a record's events name MUST be rendered as it was in the library:
  `tapped` false, no counters, no `attached_to`, no `combat`, `controller` its owner, face up,
  `entered_this_turn` false, nothing `chosen`, its library face's name, types and lines.
- **FR-042f**: The stat-change differ MUST re-read the battlefield at each snapshot moment of
  FR-042a–FR-042c, so a record's stat changes are measured from its own snapshot.

#### Model input (root § 9)

- **FR-043**: The ability encoder, `e` and the trunk MUST each be 256 wide by default.
- **FR-044**: The model input MUST follow root § 9.2–§ 9.6: line flags (active, granted,
  granted by an effect, cast with with a multikicker count, chosen) on every ability slot; a
  keyword an effect or a keyword counter grants as a granted line read through its reminder
  text, replacing the gen-2 count and keyword multi-hot; a face that is not up as ability
  slots flagged inactive; command-zone card slots for floating effects, delayed triggers and
  dungeons; card slots for the pending event's
  last known subject, the library cards of FR-024, cards exiled with a permanent and a mutated
  permanent's components; the 33 inputs of `rules/gen3-fields.json` in the places root § 9.4 gives;
  the six turn, priority and control inputs of root § 9.5 beside gen-2's acting-player inputs;
  the player slot's `max_land_plays` beside its lands played this turn, as raw plus log1p with a
  flag for unlimited;
  amounts as raw plus log1p, with thermometers where root § 9.4 names them; subtypes as one learned
  embedding per subtype, shared with chosen creature types; face state one-hot over front, back,
  flipped, melded, face down, replacing the face-down flag.
- **FR-044a**: Keyword flags MUST follow root § 9.6: a flag is kept where a selector in Forge's card
  scripts or a check in its engine names the keyword, and for protection; every other scripted
  keyword loses its flag and is read through its line; a keyword with neither flag nor fragment
  expands to its reminder text; `split_second` gains a flag; a keyword counter reads as a granted
  keyword line and every other named counter gets its own scalar input. The kept-flag list MUST be
  derived by a scan of Forge's card scripts and engine code and checked in.
- **FR-045**: A checkpoint MUST record `training_settings["input_layout"] = "gen-3"`, and every
  loader MUST feed the layout it records. Every loader MUST refuse a checkpoint of any other
  layout, gen-1 and gen-2 included, with exit 1.

#### Relation-aware trunk (root § 10)

- **FR-046**: Each record MUST carry its relations as a set of (from slot, to slot, type) triples.
  A relation adds no feature to either slot and acts only inside attention, by the score and output
  formulas of root § 10.1. Only relations from i to j enter i's reading of j. Attention dropout MUST
  apply to `a(i, j)` before it multiplies the values, and the relation value term MUST read the same
  dropped-out weights.
- **FR-047**: Each layer and head MUST have its own key table and value table, one head-wide vector
  per relation type, initialized to zero, in the `predictor` parameter group. Under `--relation-values
  off` the value tables MUST stay zero and untrained.
- **FR-048**: The layer MUST never build a vector per pair of slots: the key term is computed per
  slot and type and looked up per pair; the value term sums attention weights per slot and type and
  multiplies the value table. Attention MUST be computed explicitly, not through a fused kernel that
  does not return the weights.
- **FR-049**: The layer MUST replace `nn.TransformerEncoderLayer` in the trunk, keep gen-2's
  pre-norm, feed-forward block and dropout, and satisfy the four properties of root § 10.5, each
  checked by a test written before the layer.
- **FR-050**: The relation types MUST be those of root § 10.3's table, each name being two types,
  one per direction; `targets` MUST have four types per direction, one each for target indices 0, 1
  and 2 and one shared by index 3 and above. A card's lines MUST be tied to
  it by `line of`, the lines of one card to each other by `line of the same card`, a charm's modes
  to their root by `mode of`. Cost history MUST be a count on the card, not a relation. Same-name
  relations MUST be built from name matches, with no learned name embedding. A remembered-list entry
  MUST be a relation only when it outlives its resolution: the entry is a card or a player, and
  the snapshot is taken while no ability of the remembering card is on the stack or resolving.
- **FR-051**: Each gen-2 link feature MUST gain its relation and be kept or replaced as root § 10.4's
  table says.

#### Outputs (root § 11)

- **FR-052**: The model MUST predict the 22 new outputs of root § 11.2 with the slots and shapes
  given there, each supervised only by records that carry it. Per-card and per-player outputs join
  the per-entity head; outputs on the acting ability join the verdict head; a new global head beside
  the created-objects head carries the turn-structure and day/night outputs. The resolution outcome
  MUST be an output only, supervised on effect halves (FR-042b) over `resolved`, `fizzled`,
  `partially_fizzled` and `declined`, and the gen-2 resolution-outcome input on the acting-ability
  slot MUST be removed. The replacement result MUST supervise `rewrite` records.
- **FR-053**: The existing outputs MUST be extended as root § 11.3 says: `zone_outcome`'s new
  values, `library_bottom` set, phasing in and out distinct; `library_events` setting `scry`,
  `surveil` and `tutor` only for their own events, plus `shuffle`; each created-objects group's
  other-controller binary, subtypes, counters per type and group kind; `keywords_gained` and
  `keywords_lost` over every keyword Forge knows (`scripts/scan_output_vocabularies.py`); a signed-delta output for every named
  counter other than a keyword counter; `tap_state` supervised on the anchor of an attackers record
  carrying `tapped_by_attack` (FR-037), tapped where it is true and unchanged where it is false,
  the record supervising no other output beside its legality outputs.
- **FR-053a**: Legality outputs MUST follow root § 11.4: `target_legal` supervised on every card and
  player of a decision record (1 inside `legal_targets`, 0 outside), unsupervised for a candidate
  with no targeting clause, the union for several clauses; `blocker_legal` and `attacker_legal`
  supervised on every listed creature; attack target legal on every player, planeswalker and battle
  of an anchored attackers record; the attack/block requirement on the anchor. All train
  independently of the affected output, and playability records MUST NOT supervise the affected output.
- **FR-053b**: The verdict head MUST gain a `timing` column and one column per `failed_checks`
  identifier, `script_restriction` included.

#### Curation (root § 12)

- **FR-054**: `build-corpus` MUST take a rule's share within each sampling class as the class budget
  divided by the number of budgeted rules tagged on the class's records, and add copies of a rule's records
  beyond their natural share, the copies gen-2's class, family and signature budgets give, until the
  rule's written records reach its share, in rounds of at most one added copy per record over every
  tagged record of the class, fork records included, in seeded order, each copy going to the record's
  rule furthest below its half, bounded by the reuse cap and `--text-cap`, the text cap counting the natural copies of every record of the text in
  the class, tagged or not. Added copies come on top of the class budget. A budgeted rule is one
  the rules-to-fields map marks `trained`. A tagged rule with any other verdict gets no share and
  no added copy, and no added copy is drawn for it; its records are still counted per polarity and
  keep their natural share, and the manifest names it as unbudgeted.
- **FR-054a**: Within a rule's share, records of polarity `fires` and records of polarity
  `does_not_fire` MUST each draw half. A short half repeats up to the reuse cap, and the rest of
  it stays unfilled as the rule's shortfall; it is not given to the other half. Records of
  polarity `other` count toward the rule's written records and draw no half of their own. Every
  rule whose two sides stay unequal in a class MUST be named in the manifest.
- **FR-055**: A record tagged with several rules MUST count toward each; each added copy MUST be
  drawn for the rule furthest below its share and carry that rule as its drawn rule. A copy within the natural share
  MUST carry none. A record with no tag keeps its natural share. A protection copy (FR-058) of a
  record offering several protection rules MUST count toward its drawn rule alone, in the rule's
  written and added copies. A half's share MUST count every copy written, fork copies included,
  and added copies MUST be drawn over every tagged record of the class, fork records included, in
  a seeded order that does not depend on the order the shards arrived in.
- **FR-056**: For a record whose acting line, candidate or listed static carries a turn or step
  condition, the outcome signature MUST gain whether the condition held, read from `failed_checks`,
  `conditions_met` or `active`; met and unmet MUST draw equal budgets, a short side repeating up to
  the reuse cap; every condition that stays one-sided MUST be named in the manifest.
- **FR-057**: Interventional forks MUST resolve a text whose branch is seen on one player's turn only
  at a phase boundary of the other player's turn, under the existing fork rules and budgets.
- **FR-058**: Rare protection qualities (from a creature type, a card type, a condition, everything)
  MUST get examples from rule-labelled copies (a copy of a real record granting the quality and
  relabelling the outcomes by rule 702.16), from `collect-altered-cards` swapping a protection keyword's
  quality as a whitelisted selector, and from interventional forks granting protection mid-game, in
  amounts per-rule rebalancing sets. A rule-labelled copy MUST be made only where the snapshot shows
  what the rule reads: a target-illegal copy from a candidate acting through the first face its card
  shows (no Adventure, back face or split half); a damage-prevented copy of a permanent no clause or
  mode of the acting chain targets (`refs.targets_at_cast` and `refs.targets`), refused on a half
  without `targets_at_cast`, on damage that can't be prevented (`NoPrevention$` in the chain, an
  active `Mode$ CantPreventDamage` static on the board) and on a chain with a later clause the
  prevention would change unseen (remembering or storing what was dealt, an amount read from a
  variable); an Aura-to-graveyard copy of an Aura without bestow, its targets read as cast, written
  in a fizzled spell's shape (608.2b: `outcome` `fizzled`, its one event the card's move off the
  stack, `refs.targets` empty and `refs.targets_at_cast` the target); and no quality, nor
  protection from everything, that an Aura or Equipment attached to the protected permanent has
  (702.16c-d).
- **FR-058a**: `collect-altered-cards --round untargeted|steered` (default `untargeted`, root § 8.15)
  MUST replace the single variant round and `--variant-volume`. The untargeted round MUST generate
  one altered card of every eligible source script (single-faced, not held out under `build-corpus`'s
  holdout, perturbable) and play rounds of `--decks-per-round` matches, each altered card weighted by the
  games it lacks, until every altered card has `--altered-card-games` (default 2) games or has retired. An
  altered card retires after `--no-progress-rounds` (default 3) consecutive rounds whose games showed it
  and gave it no new game; an altered card written into decks that no game of the round showed retires
  after three times as many such rounds. An altered card's games are the distinct
  games holding a record whose acting key or decision candidate's key names its script file, in
  this run's shards and in those of each run `--continues` names. Its records carry `aimed_at`
  listing the run's `--directed-fork-rules` (`[]` when it names none).
- **FR-058b**: An altered card MUST be named `<card> Altered <h>`, `h` the first eight hex digits of the
  SHA-256 of its perturbed script; an existing file of that name MUST be reused, never rewritten.
  Every altered card of either round MUST be written to the altered-card tree with its sidecar before any deck
  holds it and MUST stay there (its records join it by key and training encodes its text from it);
  only an altered card printing a held-out text is deleted, and only before any deck holds it. A numeric
  perturbation MUST NOT set a parameter to 0.
  Only altered-card scripts may end in `.txt` in the altered-card tree: the loadable list MUST be written
  under another extension on both the Java and the Python side. A round MUST remove its staged
  altered cards from Forge's custom-cards directory when it ends.
- **FR-058c**: The steered round MUST read `--rule-counts PATH` (required; gen-3 counts of the
  corpus being collected) and find the short pairs: a rule the map marks `trained` with a declared
  detector, and a polarity (`fires`, `does_not_fire`) with fewer than `--steer-floor` (default 100)
  records over all sources, fork included; a rule no record tags is short in both. Its carriers MUST be the cards
  the rule's scenarios name and the cards `rule-counts` lists as its carriers, held-out and
  multi-faced cards excepted. Each carrier MUST get the `script_edit` of every scenario variant of
  the pair's rule and polarity that names it, and near-miss shifts (one numeric shift or selector
  swap) on a line the rule's tags act through. A pair MUST get `--steer-altered-cards` (default 2000) ×
  its shortfall ÷ the summed shortfall altered cards, at least one, each (carrier, edit) at most once.
- **FR-058d**: A steered deck MUST hold one rule's altered cards, and every record of a steered game MUST
  carry `aimed_at` listing its two decks' rules. The steered round MUST iterate: generate for every
  short pair not retired, play until each altered card has `--altered-card-games` games or retires, recount
  over the corpus and the round's shards, and retire each rule whose short polarity gained fewer
  than `--steer-min-gain` (default 1) records; no carrier and edit repeats across iterations, and
  the round ends when no unretired short pair is left or after `--steer-iterations` (default 5).
- **FR-058e**: In a steered game, `InterventionScheduler` MUST force the lines of the altered cards
  each player holds in a first pass at each boundary, before FR-057's pass and the general pass,
  in the same zones, under the same budget and once-per-line rule.
- **FR-058f**: A scenario variant whose operation is `pt`, `keyword`, `colour_type`, `counters` or
  `replace_card` MUST carry `script_edit` `{card, remove, add}`: the Forge card it changes and the
  script lines removed and added to make the scenario variant's fact. `rules_catalogue.py validate` MUST
  refuse one whose card has no Forge script or whose removed line is not in it. `rule-counts` MUST
  write, per rule, its carriers: the script files of its tags' condition entities' cards, with the
  lines its tags act through and their record counts; on a `playability` record, the candidate's
  own card with its line, and a judged card only through the keyword line the detector names.
- **FR-058g**: `collect-coverage` and `collect-altered-cards` MUST exit 1 at startup without a holdout
  source (`--exclude-cards`, `--split-from` or `--training-corpus`); the steered round MUST exit 1
  without `--rule-counts` or on counts of gen-2 records. Both MUST exit 1 when they play rounds and
  write no record of their own, or play none while units remain that no deck could hold, and MUST
  report their workers' failure lines by kind after each round and in `run.json`
  (contracts/cli.md § Both collectors); `match-outcomes --effect-records` MUST do the same at each
  status line and exit 1 when its matches wrote no effect record.
- **FR-058h**: A card Forge's card database does not hold MUST NOT be decked: `collect-coverage`
  MUST take every card the castability consult leaves unanswered, when the consult answers any,
  out of the coverage unit and the decks, and MUST report their count and share of the consulted
  pool and record both in `run.json`; no share stops the run. This is distinct from the castability
  verdict, which only ranks a card and never drops one.
- **FR-058i**: Every collecting command whose workers write effect records (`collect-coverage`,
  `collect-altered-cards`, `match-outcomes --effect-records`) MUST stop its match workers through the
  stop protocol (contracts/cli.md § Match worker stop protocol). Its match workers MUST run in
  process groups of their own, so a console Ctrl-C reaches the supervisor alone. A round's end,
  the run's end and a first Ctrl-C ask each worker to stop at its game's end and wait for it,
  killing (`taskkill /F /T`) only a worker still running `--stop-timeout` seconds after the
  request (default 600, 1 to 3600); a worker whose log holds no startup line yet (still starting
  Forge) MUST be killed at once, its stop file created first, and counted as `killed_starting`; a
  second Ctrl-C kills at once. A worker MUST recycle itself at the first game end after
  `--recycle-seconds` of its JVM's life (default 600, 300 to 86400) and be restarted, unless the
  round's stop condition already holds; one still running `--recycle-seconds` + `--stop-timeout`
  seconds after its start MUST be killed, its game cut and said so. At every status line the
  supervisor MUST also kill and restart the longest-running worker, as without the protocol, its
  game cut and said so, counted in `worker_stops.killed`; it MUST pass over a worker still
  starting Forge, one asked to stop and one already killed, and MUST kill none once the workers
  have been asked to stop. Exit 0 with the stop line is a
  normal end, never a failure; exit 0 without it, or any other code, is a crash; a worker that
  recycled itself having played no game failed to start. A round MUST be counted only after every
  worker of its pool has ended or been killed, and the command MUST NOT exit before. `run.json`
  MUST record the resolved `stop_timeout` and `recycle_seconds` and how the workers ended
  (`worker_stops`). `match-outcomes` without `--effect-records` keeps no worker log, MUST refuse
  either flag (exit 2) and kills its workers as before, which the console Ctrl-C reaches.
- **FR-058j**: The collectors' coverage and altered-card counters MUST credit no unit from a gen-3 game
  whose shard holds no game-end marker, reading the markers in the pass that already reads each
  shard (a damaged shard's game past the damage counts as cut), and MUST report the cut games each
  round and in `run.json` (`cut_games`). The worker-log scan MUST count a random-player match error
  (`Error generating match: [random-player match] `) apart from other match errors and an unwritten
  game-end marker as a kind of its own, and MUST record the latest counts of the workers'
  hook-failure report (`hook_failures`) and of their fork refusal tally (`fork_refusals`), the
  refusals counting toward no failure kind, threshold or exit code; `match-outcomes` MUST count every match played to its end
  (random-player ones, which write no outcome row, included) and its random-player match errors when
  deciding that a run collected nothing.
- **FR-059**: The game-disjoint stratum MUST keep only games between two Forge AIs; the card-disjoint
  stratum MUST admit a game naming a held-out card, random-player games included, only while it resolves
  a held-out text and every held-out text it resolves is under `--card-disjoint-text-cap`. A permanent spell's
  resolution record MUST survive `build-corpus`, keyed to the permanent's card. A decision record
  whose candidate's key is unjoinable MUST be refused as `unjoinable-key`. A `turn_action` record
  MUST NOT be written to the training or either validation stratum; the manifest counts the
  records left out by subkind.
- **FR-059a**: Every stratum MUST have the same record composition. Every collecting run of a
  corpus, the held-out coverage round included, MUST use the same `--playability-rate`,
  `--zone-candidate-rate` and `--plain-candidate-rate` (the held-out round sets none of its own),
  and `build-corpus` MUST give each validation stratum the training stratum's class mix
  (`--class-mix`) as a weight, never by repeating a record. A validation stratum writes each
  record's natural copy once (natural share 1) and drops none, and every row it writes carries its
  class's `class_weight`: over the classes it holds, the class most over its share weighs 1, and
  each other class weighs toward its share, at most `--reuse-cap`; a class the mix omits weighs 1.
  A training row's `class_weight` is 1. A reader that weighs a validation row (the explained-deviance
  sample, the freeze's standard errors) MUST multiply by it; a reader taking each record once
  MUST NOT.
- **FR-060**: The manifest MUST add the per-rule counts (FR-008's shape, four sources), per class
  and rule, by polarity, a row of the records available (distinct tagged records, fork records left out: a report figure no budget decision reads), written (every copy, fork copies included), added (the copies the budgets drew) and drawn (those drawn for this rule), each split by the same sources, and the share and shortfall, which are not split by source (the share is null on `other` and on an unbudgeted rule), for the training stratum and for each validation stratum, the one-sided conditions
  and the rules whose polarity halves stay unequal (FR-054a), the unbudgeted rules with their counts (FR-054), and the closed subtype
  and keyword lists the records name (the startup check's reference); per class, the kept records collected as forks,
  interventions, directed forks, aimed or degraded, and the resolutions acting only through
  runtime-only keys; the placement thresholds and the keyword-definition file's hash the build ran
  under; and, outside the digest, what the survey's reading met without stopping (values outside
  the wire's closed lists, shards a damaged last member ended, by path under `--records-dir`, keys
  read as no line: unresolved, undescribed or of a tree with no root), the events no output column
  reads by kind, the commit the build ran on, a hash of the sidecar trees, and every shard of each
  output stratum by file name with the records the write pass put in it, sorted by name.
- **FR-060b**: `build-corpus` MUST refuse a rules directory holding no scenario or no heads line
  before the survey, and a raw shard the survey cannot read whole before it clears `--output`; a
  shard that turns unreadable only in the write pass stops the build after `--output` was cleared,
  saying so. A clear that leaves an output directory on disk (a shard held open) MUST stop the
  build, naming what was left, before the write pass. The write pass MUST write no record past those the survey read in its shard (a shard
  grown between the passes) and count each as `dropped-unsurveyed`. The survey MUST drop whole,
  before any tally reads it, every gen-3 game whose shard holds no game-end marker (a cut game),
  and the write pass the same games, counting their records as `dropped-cut` and the games in the
  manifest's `cut_games`, inside the digest; a records set none of whose gen-3 games has a marker
  MUST be refused before `--output` is cleared, as MUST a build asking for a validation sample
  whose game-disjoint stratum is empty. Two builds of one raw corpus MUST reach one digest
  wherever it sits, whatever ran before in the process, and however `--vocab-path` and
  `--altered-card-scripts` were spelled: the manifest records both as POSIX paths relative to the
  project root, absolute outside it.
- **FR-060a**: `build-corpus` MUST read the rules-to-fields map (`rules/heads/`) once, and write
  into the manifest, for every tagged rule, its map verdict and the outputs the map names for it,
  with the map's content hash, and each rule's effective outputs: the outputs of its map entry at
  least one of its tagged records carries (a per-entity output supervised at an outcome entity of
  the tag, the affected output on a record that trains it, a verdict, global or created-objects output
  the record supervises; research R1). Rule budgets (FR-054), the rule mask (FR-061), the rule-test
  freeze (FR-071, FR-073) and `evaluate-effect-model` MUST take a rule's verdict and outputs from the
  manifest only and never read `rules/heads/`; the mask and the rule tests MUST read the effective
  outputs only. A checkpoint MUST record the manifest's map hash. A
  rerun of the map (FR-016) reaches training only through a new `build-corpus`.
#### Training (root § 13)

- **FR-061**: With n a record's natural share and d its copies written: under `--rule-mask hard`
  (default) an added copy MUST train only its drawn rule's effective outputs (FR-060a), and the
  affected output on the rule's tag entities, condition and outcome alike (FR-006), carried in the
  copy's `curation`, where the record supervises it, every other output
  masked, while a natural copy trains every output; under `--rule-mask soft` every copy trains every
  output, outputs other than those of the record's drawn rules weighing n / d on each copy. Under
  both, the outputs of every rule an added copy of the record was drawn for MUST train at full
  weight on each copy. A gen-2 lethality copy trains every output at full weight. A record from a
  directed fork or from collection aimed at a rule (one carrying `aimed_at`, `[]` included) is a
  natural record like any other: it carries
  no drawn rule of its own, its natural copies weigh as any record's do (every output at full weight under `hard`, n / d on
  the outputs of no drawn rule under `soft`), a lethality copy is made for a record's first natural
  copy in a step only,
  and only the copies rule budgets add to it carry a drawn rule. Its `aimed_at` marks it only for
  exclusion from the rule tests (FR-009, FR-072).
- **FR-062**: Each output field's loss MUST be divided by the loss of its constant prediction on the
  same records under the same distribution, clamped below at `--deviance-floor` (default 0.04 nats).
  Each list of a created-objects slot's columns is one term and MUST be divided as one, summed over
  the slots, the denominator the sum of the members' constant-prediction losses. A permanent's
  counter change MUST be a ladder of three fields as a player's mana change is (`counters_changed`,
  `counters_delta`, `counters_split` over every named counter type and other), each its own term.
- **FR-063**: Count and amount fields MUST be scored by a negative binomial likelihood in place of
  the Poisson. Gate 1's deviance margin MUST read the negative binomial deviance as the mean over the
  magnitude fields of each field's mean deviance, leaving out a field whose constant-prediction
  deviance in the stratum is at or below the main checkpoint's `--deviance-floor`, with both models
  read under the main model's dispersions and each model's own-dispersion deviance printed beside
  them. Its zone-outcome accuracy MUST be balanced over the outcomes observed in at least 10 cells,
  and is unmeasured, failing the gate, with fewer than two; so is the deviance with no field above
  the floor (FR-118 otherwise unchanged). `evaluate-effect-model` MUST refuse (exit 1) a
  `--variant-checkpoint NAME=PATH` trained as another variant than NAME, or recording another
  corpus digest or withheld keyword than `--checkpoint`.
- **FR-064**: Training MUST keep an exponential moving average of the weights over `--ema-epochs`
  (default 1) epochs, each optimizer step moving it toward the current weights by `--grad-accum` /
  (`--steps-per-epoch` × `--ema-epochs`), `--steps-per-epoch` counting micro-batches, starting from
  the weights at the end of warmup. Validation, stopping and saved
  checkpoints MUST use it. An epoch ending before warmup does is validated on the current weights
  and is neither a best candidate nor counted by `--patience`.
- **FR-065**: `resume.pt` MUST carry the averaged weights and the step they started from. A resume
  MUST refuse a change to `--rule-mask`, `--deviance-floor`, `--ema-epochs`, `--stratum-weight` or
  `--relation-values`.
- **FR-066**: `train-effect-model` MUST exit 1 when the corpus manifest carries no per-rule counts.
- **FR-067**: Each training shard's line MUST carry the pre-clip gradient norm of the key tables and
  of the value tables beside the parameter groups' norms, read on the shard's last step; the `predictor`
  group's norm still includes the tables.

#### Checkpoint selection and evaluation (root § 14)

- **FR-068**: Each epoch, on the averaged weights and from forward passes only, each validation
  stratum MUST get a stratum score: the mean of four components, each rescaled so 0 is its baseline
  and 1 is perfect and clipped below at −1: the knowledge probes at rung 3, each probe type one
  score, averaged; the damage, combat and evasion grids, each scored against the rule's outcome in
  every cell, averaged; the rule tests, each rule counting equally; the mean explained deviance over
  fields, leaving out any field whose constant-prediction loss is at or below `--deviance-floor`. The
  fields are every shipped head's output terms, the ones FR-062's denominators divide: the per-entity
  head's fields and affected output, the verdict head's fields at
  `[ACT]`, the global head's at `[GLOBAL]`, and the created-objects head's terms, one per list of a
  slot's columns, and its overflow flag.
  Rescaling: AUC as 2 × AUC − 1; R² and explained deviance as is; a grid as one minus the ratio of
  its mean absolute error to the error of predicting the grid's mean outcome in every cell.
- **FR-068a**: The validation strata MUST be curated balanced, by four rules:
  - Rule mix: each stratum MUST be built with the training stratum's rule budgets (FR-054,
    FR-054a), planned for a validation record exactly as for a training record: its natural copy
    once plus the added copies the budgets draw, at most `--reuse-cap` in all, a class's target
    being its records. Its added copies carry their rule. The explained-deviance component reads a
    stratum's records with those copies, under the run's `--rule-mask`, as training reads its own,
    each row weighed by its `class_weight` (FR-059a). Rule tests, probes, grids, gates and
    calibration read each distinct record once.
  - Rules in both strata: `build-corpus` MUST place games in the strata, within each stratum's own
    definition (the card-disjoint stratum's held-out cards, the game-disjoint stratum's games), so
    that every rule with rule-test-eligible records of both polarities has test records of both
    polarities in both halves of both strata, as far as its records allow. Game placement may
    depart from gen-2's hash threshold to achieve this; the placement is what the checkpoint's
    recorded split enumerates. A rule left out of a half is named in the manifest.
  - Polarity balance: in each half, one polarity of a rule's test records MUST hold at most r times
    as many records as the other; the larger side is subsampled by a seeded draw when the rule
    tests are frozen.
  - Probes and grids even: in each half, each probe type MUST hold at most r times the records of
    the smallest probe type, and each grid cell at most r times the records of the smallest cell of
    its grid; larger ones are subsampled by a seeded draw at the freeze. Every grid cell MUST hold
    records. A grid that edits the same records in every cell meets this by construction.

  r is one balance ratio, set in planning and recorded in the frozen set.
- **FR-068b**: Each component MUST meet a precision target in each half of both strata. An item (a
  rule test, a probe type, a grid, an output field) enters its component in a half only when its
  own score's standard error on the rescaled scale is at most 0.1; an item that misses it is left
  out and named in the frozen set. The component's standard error, √(Σ SEᵢ²) / m over its m items,
  MUST be at most 0.05. Standard errors are computed when the rule tests and probe set are frozen,
  before any model exists, from the records and their labels alone, and at the worst case the
  labels allow: an AUC's by Hanley–McNeil at an AUC of 0.5, clustered by game, so a rule whose
  test records of each polarity come from n games has a rescaled standard error of
  2·√((2n + 1) / (12n²)), which needs n ≥ 68 games; the records of one game count once. A grid whose
  rule outcome is the same in every cell has no error baseline; its standard error is unbounded and
  it is left out. The worst-case estimator for a grid and for an output field's explained deviance
  is settled in planning ([research.md](research.md), Decision E4). The freeze, and `build-corpus`
  where it can already tell, MUST exit 1 when a component misses its target, naming the stratum,
  half and component. `build-corpus` MUST exit only after writing the corpus and its manifest.
- **FR-068c**: Training runs no separate check of FR-068a or FR-068b. If an epoch nevertheless
  meets a component with nothing to score, including a deviance component left empty because every
  field falls at or below `--deviance-floor`, `train-effect-model` MUST exit 1 naming the stratum,
  half and component.
- **FR-069**: The control score MUST be the card-disjoint stratum score × `--stratum-weight`
  (default 0.5) plus the game-disjoint stratum score × (1 − it). A run MUST keep one best
  checkpoint, encoder, trunk and heads together, from the epoch with the best control score,
  replacing selection by card-disjoint validation loss. `--patience` (default 5) MUST count epochs
  without a new best control score, and a new best MUST copy `resume.pt` to `resume-best.pt`.
  A curriculum switch MUST reset the best control score and the patience count, since scores
  before and after it are not comparable. Calibration stays a reported number.
- **FR-070**: Each probe set and the rule tests MUST be split in two by game: the selection half
  feeds the control score, the reporting half scores the selected checkpoint. Each half of a probe
  set MUST be at least as large as gen-2's whole probe set. A probe that selects training records
  MUST drop repeated rows of one record, is reported, and never feeds a stratum score.
- **FR-071**: A rule's test records MUST come from games in the validation strata, found there by
  its detector. Rule tests MUST be frozen per curated corpus with the knowledge-probe set, with a
  content digest, and exclude every rule with a confirmed Forge departure that is neither patched
  nor accepted (FR-005), and every rule the map does not mark `trained` (FR-054). Neither kind
  constrains game placement under FR-068a.
- **FR-072**: Records from probe forks, interventional resolutions, directed forks and collection
  aimed at a rule (every record carrying `aimed_at`, FR-009a), records matching a scenario variant of
  polarity `other`, and records on the review list (FR-004), whose observed outcome differs from
  the expected outcome of their polarity, MUST NOT be rule-test records.
- **FR-073**: For each of a rule's effective outputs (FR-060a), a rule test MUST read the model's
  prediction at the tag's outcome entities (FR-006), only where the record's targets define the
  output, or at the record for an acting-ability output the record supervises: the
  probability of the scenario's outcome for a binary or categorical output, the expected value for a
  count or delta. Its score MUST be the AUC ranking `fires` records above `does_not_fire` records,
  averaged over the rule's outputs. A rule whose test records in a stratum hold one polarity only
  MUST be left out of that stratum's component. For a rule whose effective outputs are all
  per-entity, only test records naming an outcome entity MUST count toward n and the standard
  error, and a rule with a polarity holding none MUST be left out and named with the reason
  `no outcome entity`. A rule whose detector finds no test record in a
  half MUST be named in the frozen set as untested, and a rule with no effective output MUST be
  named untested in every half with that reason. A read at an entity the record gives no slot MUST
  be counted and logged, never dropped silently.
- **FR-074**: The knowledge-probe suite MUST gain the probes of root § 14.5: turn and step
  conditions (with casting-speed and split-second subsets), anthem, the combat grid with several
  blockers, the evasion grid's protection rows over every protection quality, the toughness sweep on
  activated damage read with "any target" and "target creature", the board-abilities ablation and
  the ability-slot noise ablation on gen-3 checkpoints, and target legality reading `target_legal`.
  Scorecards MUST add these probes and the rule tests, per half.
- **FR-075**: Each training epoch line MUST print each stratum's score and its four components, and
  the control score.

#### Operator surface (root § 15)

- **FR-076**: The commands and flags of root § 15 MUST exist with the defaults given there; defaults
  live only in the operator surface. Startup validation: every record carries `generation: 3`
  (`build-corpus`, `train-effect-model`, `evaluate-effect-model`, the knowledge probes); the corpus
  manifest carries per-rule counts, and the knowledge-probe set and rule tests are frozen for the
  corpus (`train-effect-model`); every directed-fork rule has a detector,
  a board precondition and a built operation (`match-outcomes`, `collect-altered-cards`). A failed startup check MUST exit 1, `match-outcomes`' directed-fork check 2 (FR-014). Gates still exit 0
  after any verdict.

#### Records and artifacts (root § 16)

- **FR-077**: A checkpoint MUST add the relation tables, the relation type names in table order
  (every loader refusing a checkpoint whose list differs), the averaged weights, `--rule-mask`,
  `--deviance-floor`, `--ema-epochs`, `--stratum-weight`, `--relation-values`, the manifest's
  map content hash (FR-060a), the best control score, the loss denominators and the digest of the
  selection set it was selected on. The frozen rule
  tests MUST be written with the knowledge-probe set, holding the rule tests' records and their
  halves with a content digest: one selection set per curated corpus,
  `selection-set-<corpus digest>.json` in the directory the freeze is given (`--probe-set-dir`).

#### Boundaries

- **FR-078**: The import-direction test of feature 023 MUST keep passing. The new detector and
  rule-test code lives in `effects`; the board preconditions of directed forks live in
  `forge-connector`; the catalogue scripts stay under `scripts/`.
- **FR-079**: Everything root § 2 lists as reused unchanged MUST stay as features 023 and 024 built
  it: the collectors, hooks, fork budgets and shard format except where FR-018 to FR-042 change
  them; the gen-2 encoding text, script tokenization and keyword expansion; the masked-template
  holdout and its coverage round; lethality copies; `build-corpus`'s class budgets, allocator, reuse
  cap and repacking; the random player and its share; the knowledge-probe suite and scorecards beyond
  FR-074.
- **FR-080**: Nothing root § 2 lists as out of scope is built: a controller drawing records for weak
  fields during training, thresholded or focal masks, puzzle-style starting states, a larger or
  softer random player, combat lethality copies, other rule-labelled copies, layer attribution,
  subgames and restarts, casual mechanics, banding outputs, engine procedure mid-action, derived
  characteristics, per-clause target legality.

### Key Entities

- **Rule**: a numbered rule of the Comprehensive Rules, triaged mechanical or legality, grouped in a
  unit (a three-digit section, or one keyword in 701/702).
- **Scenario**: a minimal pair of boards for one or more rules, with decisions, at least two
  scenario variants each with a polarity, its detector declaration, and any recorded Forge departure.
- **Detector**: a function from one record to the rules it shows, each with polarity and its
  condition and outcome entities. Its tags drive counts, budgets, the mask and rule tests.
- **Fork operation**: one of ten one-fact changes a directed fork applies to a live board.
- **Board precondition**: a Java predicate per directed-fork rule, judging on the live game
  whether the board meets the scenario's base variant; it decides when to fork and tags nothing.
- **Directed fork**: a fork taken when a live board meets a rule's base variant, applying one
  scenario variant's change; its records carry `aimed_at` and `directed` and never become rule-test records.
- **Aimed record**: a record carrying `aimed_at`, from a directed fork or a `collect-coverage` or
  `collect-altered-cards` run; natural in training, excluded from the rule tests.
- **Rule tag**: a detector's output on one record: a rule, its polarity, its condition entities
  (what the rule's condition reads) and its outcome entities (where its outcome falls; research
  R1). Any record may carry several.
- **Drawn rule**: the rule an added copy was drawn for, carried in the copy's `curation` member;
  absent on natural copies.
- **Natural share / added copy**: the copies gen-2's budgets give a record, and the copies beyond
  them that rule budgets add.
- **Relation**: a directed, typed (from slot, to slot, type) triple acting only inside attention,
  through per-layer, per-head key and value tables.
- **Command-zone slot**: a card slot for a floating effect, delayed trigger or dungeon, read like a
  permanent through the `e` of its source lines.
- **Stratum score / control score**: the per-stratum mean of four rescaled components, and their
  weighted mix that selects the best epoch.
- **Rule test**: per rule, the AUC with which the model's prediction separates `fires` from
  `does_not_fire` records in a validation stratum.
- **Selection half / reporting half**: the game-level split of each probe set and the rule tests.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Every scenario in the catalogue declares a detector or a reason for none, and every
  non-base scenario variant is classified into a fork operation or marked unclassifiable; `validate` passes.
- **SC-002**: `rule-counts` over a gen-3 corpus reports, for every rule with a detector, its counts
  per polarity split by natural random-player games, natural Forge-AI games and aimed records, or
  "not countable".
- **SC-003**: In a gen-3 pilot, every record carries `generation: 3`, every field of root § 8.13
  appears with a non-constant value in `field-coverage` or is listed as constant or absent with a
  reason the operator accepts, and the dropped-event report is printed.
- **SC-004**: In a gen-3 pilot, no trigger record holds a death of the state-based check that its
  trigger reached the stack during.
- **SC-005**: The trunk layer passes all four property tests, and one training step at width 256 on
  a fixed shard fits the 8 GB GPU; its step time and peak memory are reported.
- **SC-006**: After all input and output changes, the map's rerun reports a learnable count, and
  every rule it reports learnable after gen-3 lists an output and no missing input.
- **SC-007**: A gen-3 curated corpus's manifest gives, for every tagged rule in every class, its
  share, written count and shortfall per polarity, every one-sided condition and every rule whose
  polarity halves stay unequal.
- **SC-008**: A training run selects its checkpoint by control score, and its scorecard reports
  every probe and the rule tests on the reporting half, which never entered selection.
- **SC-009**: A gen-3 checkpoint loads in `encode-abilities`, `evaluate-effect-model` and the
  knowledge probes without restating any flag, and `encode-abilities` writes the gen-3 `e` cache.
- **SC-010**: For a frozen gen-3 probe set and rule tests, every component in each half of both
  strata has a worst-case standard error of at most 0.05 on the rescaled scale, and no rule's test
  records, probe type or grid cell exceeds the balance ratio r against its counterpart.

## Assumptions

- Story 2 is complete before the first gen-3 collection; the gen-3 corpus is collected from scratch
  and no gen-2 record is migrated into it or mixed with it.
- Detectors are written from the scenario declarations the catalogue holds, in the same
  agent-assisted way as the triage and heads passes, and checked against gen-2's records before
  gen-3 collection.
- The review against Forge (FR-004) starts from the suspected departures listed in
  `rules/FINDINGS.md`.
- Which rules to enable for directed forks, how many coverage rounds to run, the random-player share,
  and whether to try the soft mask are run-time decisions recorded in the gen-3 record, not
  defaults this feature fixes; the first three were taken on 2026-11-02 (FR-014b, FR-038a). The run
  plan trains with the hard mask first.
- The rule that tells a lasting remembered-list entry from a transient one is FR-050's, decided in
  [research.md](research.md) Decision C8.
- Target-index relation types are capped at four per direction (FR-050, research Decision M3); the
  checkpoint records the relation type names in order (FR-077).
- Consuming `e` in the scorer, picker, draft agent or game agent is out of scope.
- Run results land in the gen-3 record's Result section, never in this spec or the root spec.
