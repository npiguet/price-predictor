# Ability effect model — rule-balanced training (generation 3)

Normative spec for the third generation of the ability effect model: the rules catalogue
and its scenarios, per-rule detectors and directed forks, the map of rules to the model's
inputs and outputs, a new record schema and the collection changes it carries, the
relation-aware trunk, the new inputs and outputs, per-rule curation and the rule mask,
the training loss, and checkpoint selection by probes and rule tests. Rationale, evidence
and rejected alternatives live in
[`../experiments/2026-10-30-effect-model-gen3-design.md`](../experiments/2026-10-30-effect-model-gen3-design.md)
(the gen-3 record).

This spec amends [`2026-09-05-ability-effect-model.md`](2026-09-05-ability-effect-model.md)
(the base spec) and [`2026-10-06-ability-effect-model-gen2.md`](2026-10-06-ability-effect-model-gen2.md)
(the gen-2 spec), and the record-schema contract
[`023-ability-effect-model/contracts/record-schema.md`](023-ability-effect-model/contracts/record-schema.md).
Everything it does not mention stays as those documents specify. Where they disagree, this
spec governs.

Generations

| gen | what |
|---|---|
| gen-1 | the checkpoint of run `09.17f`, trained under the base spec |
| gen-2 | the arms of the gen-2 sweep, trained under the gen-2 spec |
| gen-3 | this feature: a corpus collected from scratch under a new record schema, balanced rule by rule, and a model with a relation-aware trunk |

# 1. What it does

Gen-3 indexes the effect-record corpus by the rules of the game and balances training rule
by rule. A catalogue of the Comprehensive Rules says which rules a record can show.
Detectors count the records that show each rule, and scenarios say which situations
illustrate it. Every rule is mapped to the input that decides it and the output trained on
its outcome, and the missing inputs and outputs are added together with a new record
schema.

The model reads every line of a permanent, tied to its card, and reads each link between
two objects as a typed relation in attention. A record drawn for a rule trains only that
rule's outputs. Checkpoints are selected by knowledge probes and rule tests.

The deliverable is a gen-3 corpus, a curated dataset built from it, and a gen-3 ability
encoder with its `e` cache, for the game-playing agent. The trunk and heads train the
encoder and score it; no consumer reads them.

# 2. Scope

In scope

- The rules catalogue: units, triage, scenarios, and their review against Forge (§ 4).
- Per-rule detectors, the per-rule index in the corpus manifest, and the sources that
  illustrate a rule (§ 5).
- Directed forks of live games and their board preconditions (§ 6).
- The rules-to-fields map and its rerun per layout (§ 7).
- Collection: the gen-3 record schema, every line of a permanent, keyword lines, the new
  snapshot fields, the combat snapshot, state-based checks, the playability verdict and its
  checks, resolution branches, new record coverage, the dropped-event count, record moments
  and the two altered-card rounds (§ 8).
- The model input: widths, line flags, command-zone and library slots, card, player and
  global inputs, and keyword flags (§ 9).
- The relation-aware trunk and its relation types (§ 10).
- The new outputs, the extensions of existing ones, and the legality outputs (§ 11).
- Curation by rule, condition balance, protection examples and the strata (§ 12).
- Training: the rule mask, the per-field loss scale, the negative binomial, and the
  averaged weights (§ 13).
- The control score, checkpoint selection and the new probes (§ 14).

Reused unchanged

- The collectors, hooks, fork budgets and shard format of the base and gen-2 specs, except
  where § 8 changes them.
- The gen-2 encoding text, script tokenization and keyword expansion ([gen-2 spec](2026-10-06-ability-effect-model-gen2.md) § 4,
  § 5).
- The gen-2 masked-template holdout and its coverage round ([gen-2 spec](2026-10-06-ability-effect-model-gen2.md) § 6.4, § 7).
- Gen-2's lethality copies ([gen-2 spec](2026-10-06-ability-effect-model-gen2.md) § 9).
- `build-corpus`'s class budgets, water-filling allocator, reuse cap and repacking, beside
  which § 12 adds rule budgets.
- The random player and its share of matches ([gen-2 spec](2026-10-06-ability-effect-model-gen2.md) § 6.1).
- The knowledge-probe suite and its scorecards ([gen-2 spec](2026-10-06-ability-effect-model-gen2.md) § 11.2), which § 14 extends.

Out of scope

- A controller that draws more of the records a weak output field needs during training:
  the gen-4 record.
- A thresholded or focal loss on a rule-drawn record's other outputs (§ 13.1 names the two
  mask modes only).
- Puzzle-style starting states as a source of rule records: considered once detectors and
  directed forks show which rules remain.
- A larger random-player share, or a softer random player.
- A directed fork that forces more than one play, a play made in response to a spell on the
  stack, or a charm's modes (§ 6).
- Lethality copies for combat: decided once the gen-3 combat changes (§ 8.6) are measured.
- Rule-labelled copies other than gen-2's lethality copies and the protection copies of
  § 12.3.
- Layer attribution.
- Subgames, restarting the game, and controlling another player.
- Casual mechanics and anything outside a two-player game without a sideboard:
  Attractions, stickers, tickets, companions, concession, the opening hand.
- Banding.
- Engine procedure in the middle of an action: an activation or payment in progress, the
  order of pending extra turns, effect expiry, mana emptying, event and stack order.
- Characteristics the input already shows with no change to predict, such as a colour
  derived from a mana cost.
- Entries of Forge's remembered list that do not outlive their resolution, which are not
  links (§ 10.3).
- Per-clause target legality for a spell with several targeting clauses (§ 11.4).

# 3. How it works

```
Comprehensive Rules ──► catalogue: units, triage, scenarios (§ 4)
                              │
                              ├──► detectors ──► per-rule counts on gen-2's corpus (§ 5)
                              │                         │
                              │                         ▼
                              │        directed forks and coverage rounds (§ 6, § 8.11)
                              │                         │
                              └──► rules-to-fields map ─┤──► new inputs and outputs (§ 9–§ 11)
                                       (§ 7)            ▼
                              gen-3 collection, new record schema (§ 8)
                                                        │
                                                        ▼
                              build-corpus: rule budgets, drawn rules (§ 12)
                                                        │
                                                        ▼
                              training: rule mask, one loss scale, averaged weights (§ 13)
                                                        │
                                                        ▼
                              control score from probes and rule tests (§ 14)
```

# 4. Rules catalogue

The catalogue lives in `rules/`. `rules/README.md` specifies its file formats. It reads the
2026-09-25 edition of the Comprehensive Rules.

## 4.1 Units

- Each numbered rule is one line, with its text, examples and cross-references.
- A unit is one three-digit section, such as 704. In sections 701 and 702, keyword
  actions and keyword abilities, each keyword is its own unit, such as 702.2 for
  deathtouch.
- Chapters 8 and 9, multiplayer and casual variants, are out of scope without further
  reading.

## 4.2 Triage

A triage pass sorts every rule into one category. A language model makes the pass, and a
second pass checks the first. Decisions are out of scope throughout: the model predicts
what the engine does once they are made.

| category | the rule |
|---|---|
| mechanical | the engine decides an observable outcome: a zone change, damage, a resolution or fizzle, a trigger firing. Legality rechecked at resolution, as in 608.2b, counts here |
| legality | the engine decides whether an action is allowed when it is taken: casting timing, legal targets, legal blocks |
| decision | a choice a player makes, such as ordering triggers or assigning combat damage |
| definitional | a term or characteristic with no outcome of its own |
| out of scope | cannot occur in a Forge two-player game, or is not game mechanics |

A mechanical or legality rule also carries its observability, the record kinds that could
show it, and its outcome in one sentence.

| observability | the rule shows |
|---|---|
| direct | in a record field, such as a resolution's outcome or a playability verdict |
| indirect | through a detector over a record's events, such as a state-based death after a resolution |
| needs new fields | in a game, but in no record field |
| none | nowhere |

- A rule whose outcome is a player winning, losing or drawing the game (104.2 to 104.4,
  704.5a to 704.5c) is mechanical and is not trained: no curated record holds the game's end
  (§ 12.4), and the directed-fork list names none of these rules.

## 4.3 Scenarios

Every mechanical and legality rule that some Forge card can produce gets a scenario: a
minimal pair of boards on which changing one fact flips the rule's outcome.

- A scenario sets a board, lists every decision already taken, and gives at least two
  scenario variants.
- Each scenario variant has a polarity: `fires` (the rule's effect happens), `does not fire`, or
  `other` for a third branch.
- Distinct mechanisms get distinct scenarios, even where their outcomes look alike.
- Cards are named as Forge names them. A vanilla card is preferred over one with other
  abilities.
- Expected outcomes are observable only: zone moves, life, damage, counters, power and
  toughness, whether a stack object resolved, fizzled or was countered, whether a trigger
  fired, whether an action was legal.
- Each scenario is checked against the rules text and against the Forge script of every
  card it uses.
- A scenario names the record kind and observable outcome its detector looks for, and its
  contrasting scenario variant gives the near miss the detector rejects.
- A detector counts a near miss only where its declaration names the rule's situation through
  a scoping parameter of its family (a source's keyword, API, token kind or script parameter,
  a judged entity's type or keyword, a targeted stack object, a decision taken with the stack
  holding an object). A declaration without one has a `fires` polarity only.
- A scenario variant whose operation (§ 6) is `pt`, `keyword`, `colour_type`, `counters` or
  `replace_card` carries a `script_edit`: the card it changes, as Forge names it, and the
  script lines removed from and added to that card's Forge script to make the scenario variant's one
  fact. `validate` checks that the card has a Forge script and that every removed line is in
  it. The steered altered-card round reads it (§ 8.15).

## 4.4 Review against Forge

- A record whose outcome differs from its scenario's expected outcome sends the scenario
  to review. The review rereads the rule, the card scripts and the record, and corrects the
  scenario where it was wrong.
- A disagreement that survives review is a suspected Forge departure from the rules.
- A confirmed departure is recorded on the scenario. The rule's records stay out of the
  rule tests (§ 14.4) until Forge is patched on the `effect-record-hooks` branch or the
  departure is accepted.
- A patched departure returns the rule to the rule tests with its expected outcome
  unchanged.
- An accepted departure rewrites the scenario's expected outcome to Forge's behaviour, and
  stays recorded on the scenario as accepted. The rule returns to the rule tests, scored
  against Forge's outcome.

# 5. Rule detectors and the per-rule index

## 5.1 Detectors

- A detector recognizes a rule in a record. Each scenario says what its detector looks
  for.
- Detectors range from an existing field, through a derivation over a record's events, to
  none:

  | rule | how a record shows it | detector |
  |---|---|---|
  | 702.2, deathtouch | a combat with a deathtouch creature, and the probe forks that strip it | the combat family and the probe keyword |
  | 704.5f, a creature with toughness 0 dies | a zone change during the state-based check after a resolution | derived from the effect half's events |
  | 613, layer order | the `continuous` record's result only | none |

- A detector tags each record with the rules it shows. The same tags feed the per-rule
  counts, the rule budgets (§ 12.1), the rule mask (§ 13.1) and the rule tests (§ 14.4).
- A tag names entities in two roles, defined in
  [research R1](025-ability-effect-model-gen3/research.md):
  - condition entities: what the rule's condition reads (the keyword's carrier, the acting
    source, the object a check judges);
  - outcome entities: where the rule's outcome falls (the creature destroyed, the player
    gaining life, the cards and players a target legality is written at).
- A tag whose outcome is an absence names as its outcome entities where the outcome would have
  fallen: the acting clause's targets, else its controller.
- A tag of a cost half also names as its outcome entities every entity its payment supervises
  (§ 11.6).

## 5.2 Per-rule counts

- The detectors run over gen-2's corpus before any gen-3 collection, through
  `rule-counts` (§ 15).
- Per rule, the counts separate records in which the rule's effect happens from records
  in which it does not.
- Each count is split into four sources: natural records of random-player games, natural
  records of games between two Forge AIs, aimed records (§ 5.3), and fork records, each of
  the last two whatever its game. A gen-2 record is natural.
- A fork record is the record of a damage-step probe, an intervention or a protection fork.
  It is a fork record even when it carries `aimed_at`. A directed fork's record is aimed.
- The directed-fork list (§ 6) reads counts that leave out fork records, so a combat re-run by
  its probes counts once. The rule budgets (§ 12.1) count fork copies: a half's written copies
  and a rule's totals include them. Fork records train and are written to the strata.
- The directed-fork list is decided from the two natural sources alone. Aimed records are left
  out of that decision too, because a directed fork's records would otherwise take its rule off
  the list that makes them.
- The corpus manifest of every gen-3 build carries the same per-rule counts.

## 5.3 Sources of rule records

A rule's records come from three sources, in this order of preference:

1. the collected corpus, found by the rule's detector;
2. directed forks of live games (§ 6);
3. puzzle-style starting states, out of scope (§ 2).

Collection aimed at a rule is every directed fork and every record of a
`collect-coverage` or `collect-altered-cards` run. Its records carry the envelope field
`aimed_at` (§ 8.1) and are called aimed records. A record without `aimed_at` is natural.
Aimed records never enter the rule tests, wherever their game is placed (§ 14.4).

# 6. Directed forks

A directed fork waits for a live board that meets a rule's precondition and changes the
one fact that flips its outcome. The real record and the forked one form a minimal pair
from a real game.

- The scenario's base variant is the situation the fork waits for on the live board.
  Each other scenario variant's change is the perturbation the fork applies.
- A rule enabled for directed forks has a board precondition: a hand-written Java
  predicate over the live game in `forge-connector`, registered by rule id, judging
  whether the board meets the base variant. It decides only when to fork. The fork's
  records are tagged afterwards by the rule detectors (§ 5.1) like any other record. The
  worker makes no call to Python during a game. The decisions
  that produced the forked board are the live game's.
- From the fork on, each player keeps its live controller, Forge AI or random player, and
  decides afresh, as in interventional forks. A fork is kept whether or not its decisions
  match the ones the live game goes on to make.
- Each scenario variant's change is classified into one fork operation, or marked unclassifiable
  with a reason:

  | operation | change |
  |---|---|
  | `pt` | change a creature's power or toughness |
  | `keyword` | add or remove a keyword |
  | `colour_type` | change a colour |
  | `counters` | add or remove counters |
  | `tap` | tap or untap a permanent |
  | `life` | change a life total |
  | `replace_card` | replace one card with another |
  | `remove_permanent` | take a permanent off the battlefield |
  | `add_permanent` | put a card onto the battlefield |
  | `move_card` | move a card between hand, library and graveyard, change which card sits in one of them, or empty a library |

- All ten operations are built. The damage-step probe is the existing "remove a keyword"
  operation. A scenario variant marked unclassifiable has no operation.
- An operation edits the fork's copy without the event the change would raise in a game: a
  removed permanent triggers no leaves-the-battlefield ability and goes to no zone, a card
  put onto the battlefield triggers no enters ability and no replacement, a moved card counts
  as no draw, discard or mill, and an emptied library's cards go to no zone. The per-turn
  counts stay as the live game left them.
- No operation forces a choice, a target or a timing on a player. The one play a scenario variant may
  force beside its operation is below.
- A scenario variant may force one play in its fork, made by a player its precondition binds: a cast or
  activation of a bound card's line in the fork's own step, its targets and X named or drawn
  from the fork's own random stream; a yes or no to a "you may" a bound card's line asks; or a
  bound creature's attack. A modal line is never forced. A play
  that cannot be made is a counted refusal and the fork writes nothing. The forcing player controller
  exists in the fork's copy only, and no record member marks a forced play.
- A scenario variant may keep its bound cards' records: in its fork their decision candidates and
  their triggers' not-fired evaluations are written without the sampling that drops them.
- No fork of any kind resolves a restart of the game: it ends as a counted refusal first.
- Directed forks are registered for 704.5f and 702.98a whatever their counts, and for every
  rule that gen-2's per-rule counts (§ 5.2) show with fewer than 100 `fires` records or with
  no `does_not_fire` record, where one of its scenario variants has an operation. A rule no fork can
  serve is left out with its own reason (`NOT_DIRECTED` in `scripts/rules_catalogue.py`).
  The list is `rules/directed-fork-rules.txt`.
- A rule's registered scenario variant makes the polarity its counts lack, forcing the play that
  polarity needs where Forge's AI does not make it.
- The collector evaluates each enabled rule's board precondition at every phase
  boundary. When it holds, the collector may fork, apply the operation and play the fork
  on to the end of the current turn, recording it. The fork is then discarded, and the
  live game continues unchanged.
- The fork's copy of the game carries the live game's pending delayed triggers and
  end-of-turn effects, so a fork played to the end of the turn resolves them as the live
  game would.
- An interventional fork resolves the stack and stops. Only directed forks and the
  interventional forks of § 12.3 are played on to the end of the turn.
- Each enabled rule is named in `--directed-fork-rules`, and directed forks take their own
  per-game budget, `--directed-forks-per-game`. A fork taken counts against the budget
  whether it is kept or discarded.
- Each enabled rule forks at most once per game. At a boundary where its precondition
  holds and it has not forked in this game, it forks with its own probability, drawn from a
  generator seeded per game. A rule's own probability is the property
  `effect.directed.probability.<rule>`; a rule without one takes
  `--directed-fork-probability`, and a rule at 0 is never forked.
- A rule's probability is 0 once each of its counted polarities has reached its count, 1 while a
  polarity is still at zero, and in between the larger of 0.05 and the share of the count its
  shorter polarity misses.
- A command that counts no shard (`match-outcomes`) takes, as `--directed-fork-probabilities FILE`,
  the count a polarity needs and each rule's records on its one registered polarity, which
  `scripts/rules_catalogue.py directed-rules --probabilities-output` writes from the counts file.
  It computes each rule's probability from them at start, and again at every status line with the
  forks its workers report kept added; each worker started after takes those. A rule whose
  registered scenario variants have two polarities is refused at start.
- `collect-altered-cards` recomputes the probabilities before its first round and after each round,
  from the directed forks (the games holding a record with `directed` set and `aimed_at` naming the rule,
  cut games left out) its own and its continued runs' shards hold, each shard counted once. A rule's
  counted polarities are those of its catalogue scenario variants classified into an operation, a
  fork counts under its scenario variant's polarity, and each counted polarity needs `--steer-floor`
  forks. A rule with no fork yet is at 1.
  `collect-coverage` runs no directed fork and sets none.
- When several rules match at one boundary, they are drawn in descending order of probability,
  ties broken by their order in `--directed-fork-rules`, so the per-game budget goes first to
  the rule that needs it most. A fork is taken only while the budget allows.
- Rules sharing a board, a binding and an edit are one registration (the three meld rules
  701.42a, 712.4a and 712.14c; Aura swap's 701.12e and 702.65a). It is drawn, budgeted and forked
  once a game, at the place of its first listed rule and at the largest probability among its
  listed rules, and is tallied under each of its rules.
- Each worker prints, per rule, the boundaries matched, the draws that came up a fork, the
  forks the budget blocked, the forks taken and kept, and the precondition throws; the
  supervisor sums them into `run.json` as `directed_fork_tally`. A throwing precondition reads
  as not met and is a worker-failure kind.
- A directed-fork record carries `aimed_at` set to the rules of its registration, `fork = true`,
  `interventional = false`, `directed` naming the scenario variant and the operation applied, and
  `mirror_of` null: a phase boundary leaves no live record open (§ 8.1).
- The base spec's score check against the live game before any change applies.

# 7. Rules-to-fields map

The map checks every mechanical and legality rule against the model's input layout and
output heads as the code builds them.

- A rule is learnable when an output is trained on its outcome and the model reads every
  fact that decides it.
- Each rule gets one output verdict:

  | verdict | meaning |
  |---|---|
  | trained | an existing output is trained on the outcome |
  | recorded | a record carries the outcome, and no output is trained on it |
  | missing | no record carries the outcome |
  | planned | the output is the `timing` or a failed-check column of the verdict head (§ 11.5) |

- Each rule also lists the deciding facts the model does not read, and the gen-3 fields
  that close each gap.
- `rules/heads/` holds one line per rule. `rules/MODEL-FIELDS.md` lists what the model
  reads and predicts.
- `rules/gen3-fields.json` is the list of record for gen-3's new inputs, outputs,
  extensions and fixes, and `rules/GEN3-FIELDS.md` renders it. § 9 and § 11 summarize it.
  Where it disagrees with this spec, this spec governs.
- The map is a pure reading of the layout and the scenarios. It reruns over each new
  layout, and each rerun reports the rules every change made learnable.
- Curation, training and evaluation read the map only through the snapshot
  `build-corpus` writes into the corpus manifest (§ 12.1). A rerun reaches training only
  through a new `build-corpus`.

# 8. Collection

## 8.1 Record schema version

- Gen-3 collects its corpus from scratch under a new record-schema version. A field may
  change meaning or go away relative to gen-2. The base spec's frozen-schema rule holds
  within gen-3 only.
- Every gen-3 record carries the envelope field `generation`, with the value `3`. A
  record without it is gen-1 or gen-2, told apart as the gen-2 spec specifies.
  `generation` is collection metadata and never reaches the model.
- A gen-3 aimed record (§ 5.3) carries the envelope field `aimed_at`, the list of rule
  ids it was collected for. A directed-fork record lists its rule. A `collect-coverage` or
  `collect-altered-cards` record lists the rules its run names in `--directed-fork-rules`, and
  is empty where the run names none. A `match-outcomes` record outside a directed fork
  carries no `aimed_at`.
- A directed-fork record also carries `directed`, `{variant, operation}`: the scenario
  variant's label and the fork operation applied (§ 6).
- `aimed_at` and `directed` are collection metadata and never reach the model.
- The record-schema contract's flag signatures gain one row: a directed fork, of any
  kind, has `interventional = false`, `fork = true` and `directed` set.
- `build-corpus`, `train-effect-model`, `evaluate-effect-model` and the knowledge probes
  refuse a records set holding a gen-1 or gen-2 record. `rule-counts` reads gen-2
  records.

## 8.2 Every line of a permanent

- A permanent's card slot lists its live triggers, static abilities and replacement
  effects (`getTriggers()`, `getStaticAbilities()`, `getReplacementEffects()`) beside its
  spell and activated abilities. The same holds for the lines an attachment grants.
- The lists are Forge's live ones, so a creature that has lost its abilities lists none.
- A line a permanent gains from another permanent's static is listed too.
- Spliced lines, an emblem's lines, and lines as text-changing effects leave them are
  listed.
- Each listed static carries `active`: Forge's answer to whether its condition holds now.

## 8.3 Keyword lines

- Every keyword whose fragment Forge's keyword factory produces gets a line in its card
  slot: the instance's own fragment, with its value, such as annihilator 2 or ward {2}.
  The fragment need not be printed on the card.
- The collector keeps a trait Forge marks `Secondary$ True`. Its provenance key names the
  keyword line the card prints, so the sidecar joins it.
- A protection line is read from the instance's fragment, which names its quality. The
  keyword file's template, which leaves the quality blank, is not used.

## 8.4 New snapshot fields

The snapshot gains the facts `rules/gen3-fields.json` marks `new`:

- per player: speed, the city's blessing, rad counters, the monarch, the initiative, the
  per-turn counts of `in.history`, and the number of land plays the turn allows, Forge's
  `getMaxLandPlays()`, or unlimited;
- global: day, night or neither;
- per entity: `owner`;
- per card: designations, X paid, chosen values, costs paid, history bits, order rank,
  the real face of a face-down card, printed loyalty and defense, mana cost symbols;
- floating effects and pending delayed triggers, each as a command-zone object with the
  source lines that created it, the objects it affects or remembers, its duration and
  the amount left on a counting-down shield;
- the dungeon each player is in and its current room;
- the top card of each library and every library card the record's events name;
- the cards exiled with a permanent;
- the components of a mutated permanent;
- the pending event's subject as it last existed;
- the resolving ability's die results and coin flips;
- for each static line, the permanents and players it affects.

The snapshot reports a creature's set base power and toughness as its base, and its
boosts apart from it.

## 8.5 Link sources

Each relation type of § 10.3 is collected from the Forge source its table row names. A
link made by an ability is recorded from that ability's line, not from its card.

## 8.6 Combat records

- A combat record's snapshot is taken at the start of the damage step, before any damage
  is dealt.
- The combat shape is read at the first damage event, and the assignment at any point of
  the step.
- The assignment stays in the record and is no model input (§ 9.4).

## 8.7 State-based checks

This section replaces the base spec's rule that state-based deaths attribute to the
bracket they follow.

- State-based actions have no record of their own. Their outcomes join the record of the
  action that left the board in that state. A combat damage step's record holds its own.
- A resolution's held effect half takes every death of the state-based check that follows
  it, from the check's first pass to its end, every pass included.
- Triggers reach the stack between two passes of the check. Such a trigger opens its own
  bracket without closing the held half. The held half is written when the check ends.
- The trigger's own record holds none of the check's deaths. A death filed in a held half
  stays marked as no clause's doing.
- A state-based death with no held resolution and no open damage step reaches no record,
  and the dropped-event count (§ 8.12) counts it.

## 8.8 Playability verdicts

- The collector enumerates the decision candidates of both players itself, at every
  priority stop once the state-based check is over, the player without priority included.
- A candidate is every spell and ability a player could play, the unplayable ones included,
  and every land it could play. Mana abilities are not candidates.
- A land-play candidate carries `land_play = true`; every other candidate carries `false`.
  Its verdict is Forge's `canPlayLand`: `affordable` and `has_legal_target` are true,
  `timing` is false outside its player's turn or where the player could not cast a sorcery
  and the play has no flash, and its failed checks are among `whose_turn`, `casting_speed`,
  `zone`, `static_prohibition` and `land_play_limit`.
- The random player leaves land plays to the Forge AI, as in gen-2: it never draws a
  land-play candidate.
  The AI's playability hook produces no decision records, because Forge filters a spell on
  timing before the hook and calls it for the player with priority only.
- The collector's `PlayabilityVerdict` computes `can_play`, `affordable` and
  `has_legal_target` for both players, from the rules alone:
  - mana and additional costs without the AI's cost preferences;
  - each targeting clause's candidates counted against the clause's minimum, with no target
    chosen on any clause of the candidate: targets left on the ability by an evaluation that
    did not cast it narrow no cross-target rule, and are left on it as they were;
  - a charm judged by how many of its offered modes have reachable targets in every clause of
    the mode.
- The random player filters its own plays on the same verdict.
- `legal_targets` lists every card and player the rules allow as a target of the
  candidate before any target is chosen, whatever the AI would choose or left chosen. A
  spell or ability on the stack it may target is listed as its card.
- Each candidate carries a fourth verdict bit, `timing`: Forge's `canCastTiming`.
- `can_play` is `canPlay` and `canCastTiming` together, and false when a static forbids the
  play.
- Each candidate carries `failed_checks`, the list of checks Forge found unmet:

  | identifier | check |
  |---|---|
  | `split_second` | a split-second spell is on the stack |
  | `casting_speed` | sorcery timing, for a spell without flash or an ability with `SorcerySpeed$` or a loyalty cost |
  | `whose_turn` | the turn a restriction requires |
  | `phase` | the phase or step a restriction names |
  | `combat` | a "during combat" restriction |
  | `activation_limit` | activations per turn or per game |
  | `land_play_limit` | a land play once the turn's land plays have reached the player's limit |
  | `script_condition` | a script's own condition on the board, such as "only if you control an artifact" |
  | `zone` | the zone the card must be in |
  | `static_prohibition` | a static that forbids the play |
  | `cost` | the cost cannot be paid |
  | `script_restriction` | several of the above, where Forge evaluates them together and cannot report which failed |

  A check Forge evaluates apart from the others is reported under its own identifier.
- Each `failed_checks` entry carries `responsible_static` where a static decided it. A
  candidate whose `timing` bit is false carries a `casting_speed` entry. The candidate's own
  `responsible_static` keeps its gen-2 meaning.
- Decision records are written for a sample of the candidates, drawn in two stages from the
  game's sampling stream:
  - stage 1, before evaluation: each candidate is kept at `--playability-rate`; a candidate it
    drops is not evaluated;
  - stage 2, after evaluation: a special candidate is kept; a zone candidate is kept at
    `--zone-candidate-rate` divided by `--playability-rate`; a plain candidate at
    `--plain-candidate-rate` divided by `--playability-rate`.

  | bucket | candidate |
  |---|---|
  | special | fails `static_prohibition`; or passes `zone` and fails any check but `cost` and `casting_speed` (a land play's `whose_turn` counts with `casting_speed`; `script_restriction` on a card another player controls counts with them too); or passes `zone` and is a spell or land play whose card is outside the hand, an activated ability whose card is off the battlefield, an alternative cost, a play a may-play static permits, or a spell or land play with flash only through a static while its player cannot act at sorcery speed |
  | zone | not special; fails `zone`, or fails `script_restriction` on a card another player controls |
  | plain | not special and not zone |

- A run whose `--playability-rate` is 1 evaluates every candidate and writes every special one.
- The random player draws from every enumerated candidate, written or not.

## 8.9 Resolution branches

Every resolution effect half carries `conditions_met`: for each conditional clause that
resolved in it, a clause carrying any parameter Forge's `SpellAbilityCondition` reads
(`Condition$`, `ConditionPresent$`, `ConditionPlayerTurn$`, …), whether the condition held,
keyed as `attributed_to` spells the segment; `[]` where none resolved.

## 8.10 Event notes

- A prevention that prevented nothing writes no note.
- A probe fork's damage events carry their source, recovered from the payload's
  `assignment_choices`.

## 8.11 New record coverage

- Turn-based actions get a record of kind `turn_action`, its `subkind` naming the
  action: `draw`, `cleanup_discard`, `untap`, `phasing`, `day_night`, `lore_counter`.
  Its payload is the action's events.
- A game that ends writes a `turn_action` record of subkind `game_end` as its last record,
  carrying `records_withheld` (§ 8.12). A game whose shard holds no such marker was cut:
  `build-corpus`, `rule-counts` and the collectors' counters take nothing from it.
- `turn_action` records are collected only. `build-corpus` writes none of them (§ 12.4),
  and a rule only they show gets the map verdict `recorded` (§ 7).
- Attackers records are anchored to one attacker, as blockers records are. Beside the
  anchor, the payload lists the players, planeswalkers and battles the anchor may attack,
  and whether it must attack.
- Attackers records come from the turn-based declaration of attackers only. No what-if
  attackers record is written.
- When the anchor is declared, the payload also carries `tapped_by_attack`: whether
  declaring the attack tapped the anchor, read from the declaration's tap events. The
  collector holds the record open until they arrive.
- A coverage round targets cards with an activated "any target" damage ability.
- A coverage round targets the cards named in the scenarios of the rules § 6 registers for
  their gen-2 counts.
- Neither round's list holds an excluded card (§ 12.4), and no coverage round, the card run
  and the held-out round included, decks one or credits a record acting through one.

## 8.12 Keying, random player and dropped events

- A charm mode cast through Flashback is keyed to a sidecar line.
- An ability a clone gains from the card it copies is keyed to that card's line.
- An altered card's record key names its file under `altered-card-scripts/`.
- The random player does not repeat a free activation whose resolution changes nothing.
- Under `--count-dropped-events`, the collector counts each event that arrives while no
  record is open, by event type and engine phase.
- At the untap boundary the collector writes no `continuous` record and forces no
  resolution, because no player gets priority in the untap step (502.4) and the live game has
  not re-applied its statics for the new turn there. Turn-based-action records and directed
  forks still run there.
- A game writes at most `--max-records-per-game` records. Past the cap the collector writes
  no further record of that game but its end-of-game records (fired trigger, mana, waiting rewrite,
  the live record holding the game's outcome, the marker), counts the records it withheld, and prints one line naming
  the game, the turn and the acting card of the most frequent withheld record.
- The first gen-3 pilot runs with the dropped-event count on, and reports the number of
  `mana_produced` events whose `mana_by_color` map is empty.

## 8.13 Record-schema changes

| field | where | shape |
|---|---|---|
| `generation` | envelope | integer, `3` |
| `aimed_at` | envelope, aimed records only | list of rule ids, possibly empty (§ 8.1) |
| `directed` | envelope, directed-fork records only | `{variant, operation}`: a scenario variant label and a fork operation of § 6 |
| `owner` | each snapshot entity | player ref |
| `timing` | each decision candidate's `verdict` | bool |
| `failed_checks` | each decision candidate | list of `{check, responsible_static}`, `check` an identifier of § 8.8 |
| `land_play` | each decision candidate | bool: the candidate plays a land (§ 8.8) |
| `max_land_plays` | each player | integer, or null where the player may play any number of lands |
| `conditions_met` | resolution payload | list of `{segment, met}`, `segment` the chain index `attributed_to` uses |
| `active` | each listed static line | bool |
| `anchor_attacker`, `legal_defenders`, `must_attack` | `attackers` payload | entity ref; list of player or entity refs; bool |
| `tapped_by_attack` | `attackers` payload, the anchor declared | bool |
| `must_block` | `blockers` payload | list of creature refs, in candidate order: the listed creatures a requirement makes block the anchor |
| `turn_action` | `kind` | with the subkinds of § 8.11 |
| the fields of § 8.4 | snapshot | as `rules/gen3-fields.json` gives each field's shape |
| `events` | cost-half payload | the cast card's move to the stack (§ 8.14) |
| `outcome` | effect-half payload | resolved, fizzled, partially fizzled or declined (§ 8.14); removed from the cost half |

## 8.14 Record moments

This section replaces the base spec's timing of the cost half, the effect half and the mana record.

Each record describes one moment of the game. Its snapshot is the board just before that moment, and
its events and payload are what the moment changed. No board after the moment is recorded.

| record | moment | snapshot | what it records |
|---|---|---|---|
| cost half of a spell | casting | before the card moves to the stack (601.2a): the card where it was cast from, its costs unpaid | the card's `zone_change` to the stack; the costs paid |
| cost half of an activated ability | activation | before its costs are paid | the costs paid |
| effect half | resolution | when the resolution starts, before its first clause; a modal resolution's half, before its mode's first clause | the resolution's events, including what a static does because of its last clause (an Equip's +2/+0, a keyword an Equipment grants); for a spell, the card's own move off the stack after them and before the state-based check's deaths: to the graveyard, or onto the battlefield for a permanent spell |
| mana record | a mana ability's activation | before its costs are paid and its mana is added | a `tapped` event for each permanent its cost tapped, then `mana_produced` |

- The cost half carries no outcome. It is written when its costs are paid.
- The cost half supervises no affected output (the per-entity head's probability that the
  ability changed the entity, P(affected)). Its card's move to the stack supervises nothing.
  What its costs did supervises the per-entity outputs of § 11.6.
- The effect half carries the stack item's outcome: resolved, fizzled, partially fizzled or
  declined. A fizzled or declined spell writes effect halves whose only event is its card's
  move off the stack, in the last half. A fizzled or declined ability, and a copy of a spell,
  writes effect halves with no events.
- A countered stack item writes no effect half. The countering ability's effect half holds the
  countered spell's events, `spell_countered` and its card's move off the stack, or the countered
  ability's `ability_countered`, which names the ability by its line on its host.
- A triggered ability and a copy of a spell or ability have no cost half. Their effect halves
  follow the effect-half row.
- A record's stat changes are measured from its own snapshot, at the moment the table gives.
- A permanent that enters the battlefield tapped gets a `tapped` event after its `zone_change`, in
  the record that moved it.
- A library card a record's events name (§ 8.4) is described as it was in the library: untapped,
  no counters, not attached, not in combat, controlled by its owner, face up, not entered this
  turn, nothing chosen. Its name, types and lines are its library face's.

## 8.15 Altered-card rounds

This section replaces the base spec's single variant round and its `--variant-volume`.
`collect-altered-cards --round` runs one of two rounds.

| round | altered cards | `aimed_at` | the round ends when |
|---|---|---|---|
| `untargeted` | one of every eligible source script | the run's `--directed-fork-rules`, `[]` when it names none | every altered card has `--altered-card-games` games or has retired |
| `steered` | aimed at the short (rule, polarity) pairs of a `rule-counts` file | the rules of the game's two decks | no short pair is left that has not retired |

Both rounds

- An eligible source script is a single-faced Forge script of a card that is not held out
  under `build-corpus`'s holdout and is no excluded card (§ 12.4, read from
  `--forge-editions-path`), with a parameter the base spec's perturbations can change.
- An altered card's games are the distinct games holding a record whose acting key, or decision
  candidate's key, names the altered card's script file.
- A round plays `--decks-per-round` matches at a time, as the coverage collector does, each
  altered card weighted by how many games it lacks. An altered card with no new game in
  `--no-progress-rounds` rounds whose games showed it retires. An altered card whose script was
  written into decks that no game of the round showed retires after three times as many
  such rounds. A round that gives the altered card a game resets both counts; a round whose decks
  hold none of it changes neither.
- Every altered card, steered ones included, is written to the altered-card tree as a script file with
  its sidecar before any deck holds it, and stays there for good, because its records join its
  lines by key and training encodes its text from that file. An altered card is deleted only before
  any deck holds it, when it prints a held-out text.
- An altered card is named `<card> Altered <h>`, `h` the first eight hex digits of the SHA-256 of
  its perturbed script. An altered card whose file already exists is the same script and is
  reused, so a repeated or resumed round never rewrites an altered card under its name.
- A numeric perturbation never sets a parameter to 0, because a zero amount can turn a free
  ability into one that changes nothing, which the Forge AI activates again without end.
- Every `.txt` file in the altered-card tree is an altered-card script, because Forge loads every
  `.txt` file staged into its custom-cards directory as a card. The list of altered cards Forge
  loaded is written under another extension.
- A round's staged altered cards are removed from Forge's custom-cards directory when the round
  ends.
- An altered card's lines have no prose. On either surface each is encoded from its script reading:
  the line's script opened by `[SCRIPT]`, with every `...Description$`, `TgtPrompt$`,
  `SelectPrompt$`, `ChoiceTitle$`, `CostDesc$` and `RepeatOptionalMessage$` parameter
  dropped, read by the script surface's grammar (camel case split, `$` and `|` as tokens).
  These parameters restate the card's printed wording, which the perturbation does not change.
- `build-vocab` stages the script lines of the converted trees on both surfaces, so a
  prose vocabulary holds every API name and parameter key an altered card reads. The vocabulary
  file's header records its surface, and every reader takes the surface from it.

Steered round

- `--rule-counts PATH` names the counts of the corpus being collected, written by
  `rule-counts` over its own shards.
- A short pair is a rule the rules-to-fields map marks `trained` (§ 7) with a declared
  detector, and a polarity, `fires` or `does_not_fire`, with fewer than `--steer-floor`
  records over every source of § 5.2, fork included. A rule no record tags is short in both
  polarities.
- A pair's carriers are the cards its rule's scenarios name, and the cards whose lines are
  condition entities of the rule's tags in the counted records, as `rule-counts` lists them
  (§ 16). A held-out card, an excluded card (§ 12.4) and a multi-faced card yield no altered
  card.
- A carrier gets two kinds of edit:
  - the `script_edit` of a scenario variant of the pair's rule and polarity that names the
    carrier (§ 4.3);
  - a near miss: one numeric shift or selector swap of the base spec's perturbations, on a
    line of the carrier that the rule's tags act through.
- Each pair gets `--steer-altered-cards` × its shortfall ÷ the summed shortfall altered cards, at least
  one. A (carrier, edit) pair yields at most one altered card.
- A steered deck holds the altered cards of one rule. Each record of a steered game carries
  `aimed_at`, the rules of its two decks.
- The round iterates:
  1. generate the altered cards of every short pair not retired;
  2. play them until each has `--altered-card-games` games or has retired;
  3. count the pairs again over the corpus and the round's shards;
  4. retire every rule whose short polarity gained fewer than `--steer-min-gain` records in
     this iteration.
  A later iteration draws carriers and edits no earlier one used. The round also ends after
  `--steer-iterations` iterations.
- In a steered game, the intervention scheduler's first pass at each boundary forces the
  lines of the altered cards each player holds, in the zones and under the budgets the
  other two passes use, before the pass for lines that branch on whose turn it is.

# 9. Model input

## 9.1 Widths

The ability encoder, `e` and the trunk are each 256 wide. The encoder's token, position, role and
number vectors start drawn from a normal distribution of standard deviation 0.02.

## 9.2 Lines and line flags

- What rules text describes reaches the model as lines carrying `e`, never as a
  vocabulary of effect kinds.
- Every line, a real card's as well as an altered card's, is encoded from its script
  reading (§ 8.15): the run's vocabulary is built on the script surface (`build-vocab
  --surface script`, the default), and its corpus is built against that vocabulary.
- Every ability slot carries line flags:

  | flag | set on |
  |---|---|
  | active | a line in force: its face is up, its Class level is reached, its Room door is unlocked, its static's condition holds |
  | granted | a line not printed on the card; a bare keyword is read through its reminder text |
  | granted by an effect | a line a resolved effect grants (its `grant` is `effect`) and a command-zone card's line, whatever the effect's duration |
  | cast with | the alternative-cost or kicker line a spell was cast with, with a count for multikicker |
  | chosen | the mode a modal spell chose |

- A keyword a resolved effect or a keyword counter grants is a granted keyword line, in place
  of a count and a keyword multi-hot.
- The lines of a face that is not up stay as ability slots flagged inactive. A face-down
  card carries its real face that way.

## 9.3 Command-zone and library slots

- A floating effect or a pending delayed trigger is a card slot in the command zone, read
  like a permanent. Its ability slots carry the `e` of the source lines that created it.
  Structured inputs hold only what text cannot say: its links to the objects it affects or
  remembers (§ 10.3), its duration over the three duration values, and the amount left on
  a counting-down shield.
- A dungeon is a command-zone card slot linked to its player by `in dungeon`. Its rooms
  are lines, the current room flagged active.
- The pending event's subject as it last existed gets a card slot, linked to the subject by
  `last known state of`.
- A library's top card gets a card slot, with order rank 0. A library card without an
  order rank reads as below the top.
- A library card below the top, which the snapshot holds only where the record's events
  name it, gets no card slot and no per-entity target. Its draw, mill or search reaches the
  targets only through its player's counts and library events.
- The cards exiled with a permanent and the components of a mutated permanent get card
  slots.
- A card slot carries its entity's role, one-hot over tier entity, library card, exiled
  with, mutate component and last known. A command-zone card read from a floating effect
  or a delayed trigger is a tier entity.
- A last-known copy is no permanent, whatever zone it last had: no rule, attack or block
  reaches it, and its summoning sickness reads unset.

## 9.4 New inputs

The 33 inputs of `rules/gen3-fields.json`, and the land-play limit of § 8.4, go into these
places:

| where | inputs |
|---|---|
| card slot | subtypes, face state, a face-down card's real face, is a copy, is a token, role (§ 9.3), pending-event details, can't block, can't attack and must be blocked, mana cost, printed loyalty and defense, designations, X paid, chosen values, costs paid, history, order rank |
| ability slot | line flags (§ 9.2) |
| relations (§ 10) | attached to, attacks, targets, source of, paired with (soulbond), protects (a battle's protector), linked by text (exiled with), merged with, has the same name |
| player slot | speed, city's blessing, rad counters, monarch, initiative, land-play limit, pending-event subject |
| global slot | day or night, pending-event details |
| command-zone and library card slots | floating effects, dungeons, each library's top card |
| acting-ability slot | die results and coin flips |

- Amounts are scalars as raw plus log1p, with a thermometer where the model compares
  them with damage or toughness.
- Printed loyalty and defense each carry a thermometer, as toughness does.
- Subtypes are one learned embedding per subtype, summed into the card slot. The same
  embeddings serve chosen creature types and a face-down card's real-face subtypes, the
  latter each plus one learned vector that marks them apart from the card's own subtypes.
- Face state is one-hot over front, back, flipped, melded and face down, and replaces the
  face-down flag.
- The relations row names relation types of § 10.3. Inputs placed in other rows bring
  relation types of their own as well: a floating effect its `affects`, `created by` and
  `pending on`, a dungeon `in dungeon`, a pending event's subject `last known state of`,
  a chosen object `chose`, history `damaged this turn`, goad `goaded by`, a copy `copy of`.
- A combat record feeds no damage assignment: no card slot reads `assignment_choices`.
  This amends the base spec's combat rows, which list the damage-assignment choices as
  inputs (§ Per-kind payloads) and put them in the overlays (§ Effect predictor input). The
  assignment states which creatures deal damage in the step, so a first-strike step would
  show who has first strike without the keyword. Who attacks and who blocks is read from
  the snapshot's combat status and the `attacks` and `blocks` relations.
- The pending event's details go into three slots:
  - global slot: its type one-hot, its amount, its mode one-hot, whether it is combat
    damage, and its from-zone and to-zone, each one-hot over the zones with an "other"
    column; the mode one-hot is over the modes the gen-3 fixture and the review pilots
    carry, with an "other" column;
  - card slot: whether the card is its subject, its source, its defender, among its
    blockers, and its cause; the subject's last-known copy reads as a subject too;
  - player slot: whether the player is its subject, its defender and its cause.
- The pending event's `cause` is the ref of the object that caused it, so it reads as a
  bit on that object's slot, as the source does.
- On an effect half the acting source reads no costs paid: its cast flag, mana colours, mana
  amounts, cast-from zone and mana rider are all zero, because a forced resolution's source
  paid nothing and any value would tell a forced half from a live one. An outcome that
  depends on the mana spent (converge, adamant, "if mana was spent" checks) is therefore
  not readable from an effect half. Every other card reads its costs paid.
- A face-down card's slot reads its real face's types, colours, mana value, printed power
  and toughness and number of subtypes, in a part of its own, and its subtypes through the
  subtype table as above; every other card reads zeros
  there. The face-down characteristics stay in the characteristics part.
- A card slot reads three of Forge's hidden keywords as bits: can't block (`CARDNAME can't
  block.`, `CARDNAME can't attack or block.`), can't attack (`CARDNAME can't attack.`,
  `CARDNAME can't attack or block.`) and must be blocked (`All creatures able to block
  CARDNAME do so.`, `CARDNAME must be blocked if able.`: both create a blocking requirement,
  rule 509.1c). No other hidden keyword is read.
- A rewrite record's pending event is its incoming event. Its outgoing event, result and
  replacing ability stay outputs.
- Summoning sickness reads on a permanent on the battlefield only.
- The acting source's costs paid read as not cast on an effect half: a forced resolution
  pays no cost, so the payment would tell a forced half from a live one. A cost half and
  every other card read theirs.
- Subtypes, is a copy, is a token, and the same-name, attached-to, attacks and targets
  relations read what the snapshot already records. Face state and pending-event details
  read it in part, and § 8.4 adds the rest.

## 9.5 Turn, priority and control

| input | slot |
|---|---|
| is the active player | each player |
| holds priority | each player |
| controller is the active player | each card |
| controller holds priority | each card |
| owner is the acting player | each card |
| owner differs from controller | each card |

The acting-player inputs of gen-2 stay.

## 9.6 Keyword flags

- A keyword keeps its flag where a selector in Forge's card scripts names it, or where
  Forge's engine checks it by name. Protection keeps its flag.
- A scripted keyword that no selector names and the engine never checks loses its flag;
  its line carries it. The list follows from the selectors in Forge's card scripts and the
  keyword checks in its engine code.
- A keyword with neither a flag nor a fragment expands to its reminder text, as an
  unknown keyword does.
- The keyword flags gain `split_second`.
- A keyword counter reads as a granted keyword line. Every other named counter gets a
  scalar input of its own.

# 10. Relation-aware trunk

This section replaces the gen-2 spec's rule that no other positional scheme is added.

## 10.1 Attention

- A relation is a directed, typed link from one slot of a record to another. A record
  carries its relations as a set of (from slot, to slot, type) triples over its slots.
- A relation is not a slot, and it adds no feature to the slot at either end. It acts
  only inside attention.
- One pair of slots can carry several relations, in either direction.
- In one head of one layer, with `q`, `k` and `v` the head's query, key and value of a
  slot, `d` the head width, `R(i, j)` the set of relation types from slot i to slot j, and
  `K_r` and `V_r` the key and value vectors of type r (§ 10.2):

  ```
  score(i, j) = q_i · (k_j + Σ_{r ∈ R(i, j)} K_r) / √d
  a(i, j)     = softmax over j of score(i, j), padding masked
  out_i       = Σ_j a(i, j) · (v_j + Σ_{r ∈ R(i, j)} V_r)
  ```

- The key vectors change how much i attends to j. The value vectors change what i
  receives from j.
- Only the relations from i to j enter i's reading of j. When j reads i, the relations
  from j to i apply, which are types of their own (§ 10.3).
- The rest of the layer is gen-2's: pre-norm, the feed-forward block and dropout, as
  `nn.TransformerEncoderLayer` with `norm_first=True` computes them.
- Attention dropout applies to `a(i, j)` before it multiplies the values. The relation
  value term reads the same dropped-out weights as `v_j`.
- The trunk's layer replaces `nn.TransformerEncoderLayer`. With both relation tables at
  zero it computes what the stock layer computes.
- Every gen-3 checkpoint is trained with this trunk.

## 10.2 Relation tables

- Each layer and each head has its own key table and value table, one vector per relation
  type, each one head wide.
- The tables start at zero.
- The tables belong to the `predictor` parameter group. They share its learning rate, weight
  decay and gradient clip.
- Under `--relation-values off`, the value tables stay at zero and are not trained.
- The layer never builds a vector per pair of slots. The relation terms are computed per
  relation type, so their cost grows with batch × slots × relation types:
  - key term: `q_i · K_r` is computed once for each slot i and each type r, then looked
    up for each pair (i, j) by the types in `R(i, j)`;
  - value term: for each slot i and type r, the weights `a(i, j)` over the slots j with
    r in `R(i, j)` are summed, and the sums multiply the value table.
- The value term reads the attention weights, so the layer computes attention explicitly,
  not through a fused attention kernel that does not return them.

## 10.3 Relation types

- The table below lists every relation type. Each name in its last column is two types,
  one per direction. Where a row names the direction ("from the line", "from a card to a
  player"), that is the forward one.
- Links of one family share its types, and the slots at the two ends say which link it
  is: an Aura's and an Equipment's link to the permanent they are attached to are both
  `attached to`.
- A family has several types where the rules give one of its links behaviour no line
  states (`in band with`, `must block`), or where the text that gives a link its meaning
  sits at the other end (`bound to`).
- A relation names its partner and carries no number. A count or amount about a link is
  a feature of a slot (§ 10.4).
- A card's lines are tied to it by `line of`, in both directions, and the lines of one
  card are tied to each other by `line of the same card`. A charm's mode slots are tied to
  their root by `mode of`.
- A link made by an ability points from that ability's line.
- A mutated or melded permanent's cards contribute their lines through `line of`.
  `merged with` records which cards leave the battlefield with it.
- Cost history, such as devour, delve, convoke, emerge and exploit, is a count on the
  card, not a relation.
- Two slots whose names match are related by `has the same name`, and so are a slot and
  a name chosen earlier that it matches. A last-known copy and its own card are not. No
  name embedding is learned.
- An entry of Forge's remembered list is a link only when it outlives its resolution: the
  entry is a card or a player, and the snapshot is taken while no ability of the
  remembering card is on the stack or resolving.
- `targets` has four types per direction: one each for target indices 0, 1 and 2, and
  one shared by index 3 and above.

| family | examples | Forge source | relation, one type per direction |
|---|---|---|---|
| a card's own lines | a card and its abilities, a charm's modes, the cards of a mutated or melded permanent | the entity each ability slot is built from, `getMergedCards`, `getMeldedWith` | line of, line of the same card, mode of, merged with |
| attachment | Aura, Equipment, Fortification, bestow, reconfigure, a Curse on a player | `getAttachedTo`, `getPlayerAttachedTo` | attached to |
| combat | attacks, blocks | the combat status | attacks, blocks |
| | banding | `Combat.getBandOfAttacker` | in band with |
| | a lure, "must block" | `getMustBlockCards` | must block |
| | goad | `getGoaded` | goaded by, from a card to a player |
| the stack | targets, a source, the object a trigger is about | each stack object's targets and source, the triggered object | targets (one type per target index), source of, triggered by |
| statics and floating effects | an anthem, "creatures can't block this turn", Exploration's extra land play | the per-static affected list of cards and players (§ 8.4), `getEffectSource` | affects, from the line to a card or a player; created by |
| delayed effects | "return it at the beginning of the next end step", Sneak Attack's sacrifice | the objects a delayed trigger holds | pending on |
| linked by a line's text, rule 607 | Oblivion Ring, Banisher Priest, champion, imprint, hideaway, lasting remembered objects | `getExiledWith`, `getImprintedCards`, `getUntilLeavesBattlefield`, `getRemembered` | linked by text, from the line |
| an exiled card acting through a permanent | cipher, haunt | `getEncodingCard`, `getHaunting` | bound to, from the exiled card to the permanent |
| control and ownership | controls, owns | `getController`, `getOwner` | controls, owns |
| | Control Magic, "for as long as" | `getGainControlTargets` | control granted by |
| copies | a Clone, a token copy, a copied spell | `getCopiedPermanent`, `getCloneOrigin` | copy of |
| pairs and protectors | soulbond, a battle's protector | `getPairedWith`, `getProtectingPlayer` | paired with, protects |
| an object chosen | "choose a creature", Stuffy Doll's chosen player, the player a gift is promised to | `getChosenCard`, `getChosenPlayer`, `getPromisedGift` | chose, from the line |
| this turn's history | Sengir Vampire, a creature that blocked or was blocked this turn, crewed or saddled this turn | `getDamageHistory`, `getBlockedThisTurn`, `getCrewedByThisTurn`, `getSaddledByThisTurn` | damaged this turn, fought this turn, crewed by |
| names | the legend rule | the names in the snapshot | has the same name |
| dungeons | the dungeon a player is in | the player's dungeon | in dungeon, from the dungeon to the player |
| pending events | the subject of a pending event as it last existed | the pending event's subject | last known state of |

## 10.4 Gen-2 link features

Each gen-2 feature that describes a link gains its relation. The feature stays as a slot
feature unless the relation carries everything it says.

| gen-2 feature | relation | the feature |
|---|---|---|
| card is attacking | attacks, to the player, planeswalker or battle attacked | kept |
| card is blocking | blocks | kept |
| attacker became blocked | blocks | kept: it stays set after every blocker has left, when no relation is left |
| number of blockers | blocks | kept: a count |
| card is attached | attached to | replaced by the relation |
| card or player is a target of the acting ability | targets, from `[ACT]` | kept: set, and the relation read, for a card targeted itself, a spell on the stack or gone from it since included; a permanent whose ability on the stack is the target is not targeted itself |
| card is the acting ability's source | source of | kept |
| controller is the acting player | controls, from each player slot | kept |
| stack object's number of targets, divided amounts and up-to counts | targets, from the stack object | kept: counts and amounts |
| charm-mode flag | mode of | kept: it marks a mode line among the card's lines |

## 10.5 Layer properties

The trunk's layer has these properties, each checked by a test:

- With both relation tables at zero and its weights copied from an
  `nn.TransformerEncoderLayer`, it reproduces that layer's outputs and gradients in fp32.
- Permuting the slots and the relations together permutes its outputs the same way.
- A relation from slot i to slot j changes the layer's output at i and not at j.
- On a toy task only a relation can solve, reading a feature of the partner among
  identical-looking slots, a small model learns with the relation and stays at chance
  with the tables at zero.

# 11. Outputs

## 11.1 Field types

- A new output is a binary, a count, a signed delta, a categorical, a multi-binary or a
  split, supervised only by the records that carry it.
- A split divides a total among classes: a softmax gives each class its share, and its
  loss is `-Σ count · log share` over the classes, each unit of the total counting once.
- Per-card and per-player outputs join the per-entity head. Outputs on the acting ability
  join the verdict head.
- A global head beside the created-objects head carries outputs that belong to no card or
  player.

## 11.2 New outputs

The outputs of `rules/gen3-fields.json` the model has, every one but `out.game_lost` (§ 12.4):

| output | slot | shape |
|---|---|---|
| copies | stack object and card | count of copies of a spell; binary for a permanent becoming a copy |
| designations changed | card | multi-binary gained and lost over the designations a record writes a change of: goaded and phased out; count of Class levels gained; binary each for a door unlocked, paired, protector changed, merged |
| face after | card | categorical over the face states, where a face change names the card or it enters |
| cost adjustment | verdict head, decision records | signed delta per mana symbol kind against the printed cost |
| player state change | player | binary each for became the monarch, took the initiative, gained the city's blessing, ventured, completed a dungeon; count of speed gained |
| combat status change | card | binary each for removed from combat, became blocked, put onto the battlefield attacking or blocking |
| subtypes changed | card | multi-binary gained and lost over every subtype Forge knows; supertypes as a second pair |
| abilities changed | card | count of non-keyword abilities gained; binary for abilities lost; binary for text changed |
| resolution outcome | verdict head, effect halves | categorical: resolved, fizzled, partially fizzled, declined (§ 8.14) |
| turn structure change | global head | counts of extra turns, turns skipped, extra steps or phases, steps or phases skipped |
| day/night change | global head | categorical: became day, became night, unchanged |
| base P/T delta | card | signed delta of base power and of base toughness, against the previous base |
| effects created | verdict head | count of effect objects and delayed triggers the resolution created |
| targets changed | stack object | binary |
| replacement result | verdict head, rewrite records | categorical over Forge's `ReplacementResult` |
| attack target legal | legality, card and player | binary per defender, on an anchored attackers record |
| attack/block requirement | legality, card | binary: must attack, on anchored attackers records; must block the anchored attacker, on blockers records |
| damage prevented | card and player | count |
| regenerated | card | binary |
| rad delta | player | signed delta |
| energy delta | player | signed delta |

- No output states the game's end: no curated record holds it (§ 12.4), and a
  `player_lost`, `player_won` or `game_drawn` event derives no target.
- The resolution outcome is an output only, not an input on the acting-ability slot.
- The replacement result supervises `rewrite` records, which the base spec leaves
  unsupervised.

## 11.3 Extensions of existing outputs

- `zone_outcome` gains shuffled into library, to command zone, entered the battlefield
  apart from a blink, and ceased to exist. `library_bottom` is set where it applies.
  Phasing in and phasing out are distinct outcomes. A card changing face is `face_changed`;
  there is no separate transformed outcome.
- `library_events` sets `scry` for a scry only, `surveil` for a surveil and `tutor` for a
  tutor, and gains `shuffle`.
- A player's mana delta is three fields, each trained only where the one before it fires:

  | field | type | trained |
  |---|---|---|
  | `mana_changed` | binary: the player's mana pool changed | every player row; silent 0 |
  | `mana_delta` | signed delta: mana added minus mana lost, all colours together | where the pool changed |
  | `mana_split` | split of the total's units over W U B R G C | where the pool changed |

  A pool whose per-colour sums are all zero did not change. A pool that loses one colour as
  it gains another has no split, and its `mana_split` is unknown. A rule-map output
  `mana_delta_<colour>` is read off the three: the probability the pool changed, times the
  expected total, times the colour's share; its target is the colour's amount, signed as
  the total.
- A permanent's counter change is three fields of the same shape, each trained only where
  the one before it fires:

  | field | type | trained |
  |---|---|---|
  | `counters_changed` | binary: the permanent's counters changed | every permanent row; silent 0 |
  | `counters_delta` | signed delta: counters added minus counters removed, all types together | where the counters changed |
  | `counters_split` | split of the total's counters over every named counter type, then other | where the counters changed |

  Counters whose per-type sums are all zero did not change. Counters that move one type
  down as another goes up have no split, and their `counters_split` is unknown. A keyword
  counter and a type the list lacks are split as other. A rule-map output
  `counters_delta_<type>` is read off the three as `mana_delta_<colour>` is.
- Each created-objects group carries a binary for being controlled by a player other than
  the actor, its subtypes, its counters per type, and a group kind for effect objects (an
  emblem and a delayed trigger are each one). A record's continuous effects group by their
  layers, and all its delayed triggers form one group. A card made outside the game
  (`card_made`) is no group, and no output column reads the event: no kept record carries
  one (§ 12.4).
- The created-objects head's loss has one term per list of a slot's columns, each summed
  over its columns and the four slots, and one term for the overflow flag:

  | term | columns |
  |---|---|
  | present, scripted, count, power, toughness, other controller | one each |
  | subtype count, keyword count | one each: how many subtypes, and how many keywords, the group has |
  | counters | one per counter type, then other |
  | kind | token, effect |
  | types | one per card type |
  | subtypes, keywords | a split each: a softmax over every subtype, and every keyword |

- A slot's subtypes and keywords are each scored as a split, `-Σ count · log share` over
  the list's softmax, so a group with none trains its split nothing. A slot's subtypes or
  keywords are read as its count's worth of the largest shares.

- A slot no group fills supervises its present flag alone, at 0.
- A token group supervises only what its `token_created` event establishes:
  - power and toughness where its types include Creature or the subtype Vehicle;
  - types, subtypes, keywords, power and toughness only where the event carries
    characteristics, and whether it is scripted where the event carries characteristics or
    names a token script;
  - the controller bit and the counters where the characteristics name them;
  - present, count and kind always.
- `keywords_gained` and `keywords_lost` cover every keyword Forge knows.
- The subtype list is every subtype of Forge's `TypeLists.txt`, in its order; the keyword list
  is the overlay keywords, then every keyword of Forge's `Keyword` enum alphabetically.
  Any subtype and any keyword can be gained or removed, so neither list depends on the corpus.
  `scripts/scan_output_vocabularies.py` writes them from Forge, and with them the output widths
  (565 subtypes and 203 keywords).
- With those lists the per-entity head is 1,929 columns (66 fields, 238 of the columns for
  the counter fields), each created-objects slot 803 columns (3,213 for the head), the
  verdict head 169, the global head 7 and the value head 541.
- Every named counter other than a keyword counter is a class of `counters_split`.
- `tap_state` is supervised on the anchor of an attackers record carrying
  `tapped_by_attack`: tapped where it is true, unchanged where it is false. The record
  supervises no other output beside its legality outputs.

## 11.4 Legality outputs

This section replaces how the base spec derives targets from playability records.

- On a decision record, `target_legal` is supervised on every card and player in the
  record: 1 for those in the candidate's `legal_targets`, 0 for the others. It trains
  independently of the affected output. A candidate with no targeting clause leaves it
  unsupervised.
- For a candidate with several targeting clauses, `target_legal` labels the union of the
  clauses' legal targets.
- On a blockers record, `blocker_legal` is supervised on every creature the record lists:
  1 for the legal blockers, 0 for the forbidden ones. `attacker_legal` is supervised the
  same way on an attackers record.
- On an anchored attackers record, attack target legal is supervised on every player,
  planeswalker and battle: 1 for those in `legal_defenders`, 0 for the others. The
  attack/block requirement is supervised on the anchor.
- These outputs train independently of the affected output.
- Playability records do not supervise the affected output.

## 11.6 Cost-half outputs

This section replaces how the base spec derives targets from the cost half.

- A cost half supervises no affected output.
- It supervises these outputs at the entities its `costs` name, independently of the
  affected output:

| `costs` member | entity | output |
|---|---|---|
| `sacrificed`, `discarded` | each card named | `zone_outcome` died, the move to the graveyard |
| `exiled` | each card named | `zone_outcome` exiled |
| `returned` | each permanent named | `zone_outcome` to hand |
| `tapped` | each permanent named | `tap_state` tapped |
| `untapped` | each permanent named | `tap_state` untapped |
| `counters` | the acting source, where it is on the battlefield | each type's signed counter delta |
| `life` | the acting source's controller | `life_delta` of minus the life paid |

- A permanent two members name, tapped and sacrificed, takes both outputs.
- `costs.counters` names no permanent: a source off the battlefield supervises no counter delta.
- No other entity and no other output of a cost half is supervised, and no output takes its
  silent value on a cost half.
- `revealed`, `exerted`, `convoked` and `delved` supervise no per-entity output.
- `mana_by_color` supervises the verdict head's `mana_paid`.
- A reader of a cost half's outputs reads them conditionally, never scaled by P(affected).

## 11.5 Verdict head columns

The verdict head gains a column for `timing` and one for each identifier of
`failed_checks`, `script_restriction` included (§ 8.8).

# 12. Curation

## 12.1 Rule budgets

- A record's natural share is the number of copies gen-2's class, family and signature
  budgets give it.
- A rule's share is taken within each sampling class: the class budget divided by the
  number of budgeted rules tagged on the class's records (§ 5.1).
- `build-corpus` reads the rules-to-fields map (`rules/heads/`) once. It writes into the
  manifest, for every tagged rule, the map's verdict and the outputs the map names for it,
  with the map's content hash. Rule budgets, the rule mask (§ 13.1), the freeze of the rule
  tests (§ 14.4) and `evaluate-effect-model` take a rule's verdict and outputs from the
  manifest only.
- The manifest also records each rule's effective outputs: the outputs of its map entry that
  at least one of its tagged records carries. A record carries a per-entity output it
  supervises at one of the tag's outcome entities, the affected output where it trains
  it, and a verdict, global or created-objects output it supervises. The rule mask and
  the rule tests read the effective outputs only.
- A budgeted rule is one the manifest's map snapshot marks `trained` (§ 7). A tagged rule with
  any other verdict gets no share and no added copy. Its records are still counted per
  polarity and keep their natural share, and the manifest names it as unbudgeted.
- Within a class, `build-corpus` adds copies of a rule's records beyond their natural
  share until the rule's written records reach its share, in rounds of at most one added copy
  per record. A record leaves the rounds once none of its rules is below its half. The reuse cap and `--text-cap` bound the added copies.
- Added copies come on top of the class budget.
- Within a rule's share, records of polarity `fires` and records of polarity
  `does not fire` each draw half. A short half repeats up to the reuse cap. The rest of it
  stays unfilled, as the rule's shortfall, and is not given to the other half.
- Records of polarity `other` count toward the rule's written records and draw no half of
  their own.
- A record tagged with several rules counts toward each. Each added copy is drawn for the
  rule furthest below its share. A record with no tag keeps its natural share.
- An added copy carries the rule it was drawn for, its drawn rule, and that rule's tag
  entities in both roles (§ 5.1). A copy within the natural share carries none. A rule tag is a detector's output on a record; a drawn rule is the rule
  one added copy was drawn for.
- The manifest records, per class, rule and polarity, the records available, the share,
  the records written and the shortfall, each split by the sources of § 5.2, and
  names every rule whose two polarity halves stay unequal in a class. The records available are the
  distinct tagged records of the rule with fork records left out, a figure the manifest
  reports and no budget decision reads; the records written count every copy, fork copies
  included.
- A half's share counts every copy written for it, fork copies included. Added copies are
  drawn over every tagged record of the class, fork records included, in a seeded order
  (`--seed`) that does not depend on the order the shards arrived in, one added copy per
  record per round.

## 12.2 Condition balance

- For a record whose acting line, candidate or listed static carries a turn or step
  condition, the outcome signature gains whether the condition held, read from
  `failed_checks`, `conditions_met` or the static's `active`.
- Met and unmet then draw equal budgets, and a short side repeats up to the reuse cap.
- The manifest names every condition that stays one-sided.
- Interventional forks resolve a text whose branch is seen on one player's turn only at a
  phase boundary of the other player's turn, under the existing fork rules and budgets.

## 12.3 Protection examples

Rare protection qualities, from a creature type, a card type, a condition or everything,
get examples from three sources, in amounts per-rule rebalancing sets:

- Rule-labelled copies: a copy of a real record grants a creature a protection quality and
  relabels the outcomes by rule 702.16: damage prevented, a block or target made illegal,
  an Aura put into the graveyard.
- Altered-card scripts: `collect-altered-cards` swaps a protection keyword's quality as a
  whitelisted selector.
- Interventional forks: a fork grants protection mid-game and plays the turn on.

## 12.4 Strata and refusals

- The game-disjoint stratum keeps games between two Forge AIs. The card-disjoint stratum
  keeps a game naming a held-out card, random-player games included, when the game resolves a
  held-out text and every held-out text it resolves has fewer than `--card-disjoint-text-cap`
  games in the stratum (0 sets no cap). A held-out game it does not keep is written to no
  stratum.
- Every stratum has the same record composition:
  - every collecting run of the corpus, the held-out coverage round included, uses the same
    `--playability-rate`, `--zone-candidate-rate` and `--plain-candidate-rate`;
  - `build-corpus` gives each validation stratum the training stratum's class mix
    (`--class-mix`) as a weight: each record's natural copy is written once, none is dropped,
    and every row carries its class's `class_weight`. The class most over its share weighs 1,
    each other class weighs toward its share, at most `--reuse-cap`, and a class the mix omits
    weighs 1. A training row weighs 1.
- Each validation stratum is built with the training stratum's rule budgets (§ 12.1), planned
  for a validation record as for a training record: its natural copy plus its added copies, at
  most `--reuse-cap` in all, its added copies carrying their rule. The explained-deviance
  component (§ 14.1) reads a stratum's records with those copies, under the run's
  `--rule-mask`, as training reads its own, each row weighed by its `class_weight`. Rule tests,
  probes, grids, gates and calibration read each distinct record once.
- `build-corpus` places games in the strata, within each stratum's own definition (the
  card-disjoint stratum's held-out cards, the game-disjoint stratum's games), so that every
  rule with rule-test records of both polarities has test records of both polarities in
  both halves (§ 14.2) of both strata, as far as its records allow. Game placement departs
  from the gen-2 spec's hash threshold where this needs it. The checkpoint's recorded split
  enumerates the placement. A rule left out of a half is named in the manifest.
- A permanent spell's resolution record survives `build-corpus`, keyed to the permanent's
  card.
- A decision record whose candidate's key is unjoinable is refused as `unjoinable-key`.
- A record whose own changes end the game is refused as `game-end`, in every stratum, before
  any copy is planned: a `player_lost` or `player_won` event among its payload's events, or a
  player its own life or poison changes take to 0 life or 10 poison. Forge performs no
  state-based action once the game is over, so such a record shows no creature death its
  damage caused. The raw corpus keeps these records, and the game-end marker is unchanged.
- The manifest counts the refused records by reason and by reason and sampling class.
- A `turn_action` record is written to no stratum. The manifest counts the records left
  out by subkind.
- An excluded card is one no sealed pool deals: every listing of it in Forge's editions
  (`--forge-editions-path`), the listings of `Promo` editions left out, is in an edition of
  type `Other` (Vanguard), or of type `Online` or `Funny`, the types
  `sealed generate-pools` deals from no set of, or in a `[rebalanced]` section (Alchemy's
  rebalanced cards). A card whose name starts with `A-` (Forge's name for every Alchemy
  rebalanced card) is excluded whether or not an edition lists it, and so is a card whose
  Forge script (`--forge-cards-path`) uses the `MakeCard` API anywhere (a spell, an ability,
  an SVar a trigger or static executes), whatever its editions; any other card no edition
  lists is not excluded.
- A record any of whose acting keys is an excluded card's script, or an altered copy of one
  (§ 8.15), is written to no stratum, in every stratum's games, in both passes, before it is
  admitted: no budget, rarity, placement or rule-test count includes it, and its tags count
  under `refused`. The rest of its game is placed as before; an excluded card on the board
  drops nothing. The manifest counts these records as `dropped-excluded-card` in
  `per_stratum` and records `excluded_cards_digest`, the sha256 of the sorted excluded card
  names (the `MakeCard` cards among them) and the `A-` rule, inside its digest.

# 13. Training

## 13.1 Rule mask

For a record, n is its natural share and d the number of its copies written, natural and
added.

- Under `--rule-mask hard`, an added copy trains the effective outputs (§ 12.1) of the
  rule it was drawn for, and the affected output on that rule's tag entities, condition and
  outcome alike (§ 5.1), where the record supervises it. Every other output is masked. A copy within the natural share
  trains every output.
- Under `--rule-mask soft`, every copy trains every output. Outputs other than those of a
  rule an added copy was drawn for weigh n / d on each copy.
- Under both, the outputs of every rule an added copy of the record was drawn for train at
  full weight on each copy of that record.
- A gen-2 lethality copy trains every output at full weight.
- A record from a directed fork or from collection aimed at a rule is a natural record. It
  carries no drawn rule of its own, and its natural copies weigh as any record's do: every
  output at full weight under `hard`, n / d on the outputs of no drawn rule under `soft`.
  Its `aimed_at` only excludes it from the rule tests (§ 14.4).
- A gen-2 lethality copy is made for a record's first natural copy in a step only, never
  for its other natural copies or its added copies.

## 13.2 One loss scale

- Each output field's loss is divided by the loss of its constant prediction on the same
  records, with that denominator clamped below at `--deviance-floor`.
- The constant prediction is computed under the same distribution as the field's own
  loss.
- The records are a seeded sample of training steps, prepared as training prepares them:
  the rarity-weighted draw, the lethality copies and the rule mask. Each sampled shard is
  read for the steps an epoch gives a shard, until 768 steps are planned. The draws are
  keyed by the run's seed and an epoch no training epoch has, so any worker count draws
  the same sample.

## 13.3 Counts and amounts

Count and amount fields are scored by a negative binomial likelihood, in place of the base
spec's Poisson. Gate 1's deviance margin reads the negative binomial deviance.

## 13.4 Averaged weights

- Training keeps an exponential moving average of the weights, spanning `--ema-epochs`
  epochs: each optimizer step moves the average toward the current weights by
  `--grad-accum` / (`--steps-per-epoch` × `--ema-epochs`), with `--steps-per-epoch`
  counting micro-batches.
- The average starts from the weights at step `max(end of warmup, curriculum switch +
  --steps-per-epoch)`, the switch being the first step of `--curriculum-epoch`. A run with
  no switch (`--curriculum-epoch` 1 or below) starts it at the end of warmup.
- At the curriculum switch the learning rate re-warms: the scheduled rate is multiplied by
  `(step - switch) / --curriculum-rewarm-steps` until that factor reaches 1. A
  `--curriculum-rewarm-steps` of 0 re-warms nothing.
- Validation, stopping and the saved checkpoints use the averaged weights. An epoch that
  ends before the average starts is validated on the current weights, and is neither a
  best candidate nor counted by `--patience`.
- `resume.pt` carries the averaged weights and the step they started from.
- A resume refuses a change to `--relation-values`, as to any flag that fixes the model's
  shape. A change to `--rule-mask`, `--deviance-floor`, `--ema-epochs`, `--stratum-weight`,
  `--curriculum-rewarm-steps` or another training flag continues, with a warning naming
  both values. The re-warm and the average's start follow from the step, the warmup
  `resume.pt` records and the curriculum's flags, so `resume.pt` stores nothing more for
  them. A resume under another `--steps-per-epoch` carries the step, the warmup and the
  average's start over by the ratio of the two.

# 14. Checkpoint selection and evaluation

This section replaces the base spec's best checkpoint by card-disjoint validation loss,
and the gen-2 spec's patience and `resume-best.pt` rules, which read that loss.

## 14.1 Control score

- Each validation stratum has a stratum score, computed on the averaged weights each
  epoch from forward passes only, over that stratum's records. Its components:
  - the knowledge probes read at the model's own prediction, rung 3 of the gen-2 ladder:
    each probe type one score, averaged into one component;
  - the damage grid, the combat grid and the evasion grid, each scored against the rule's
    outcome for every record in every cell, averaged into one component, each grid counting
    equally. The combat grid's score is the mean of its variants' scores (the keyword
    granted, the creature read, one block or several). A grid with no variant scored is
    left out of the mean;
  - the rule tests (§ 14.4), each rule counting equally;
  - the mean of every output field's explained deviance, each field counting equally. The
    output fields are the ones § 13.2 divides, in every shipped head: the per-entity
    fields and affected output, the verdict and global fields, and the created-objects head's terms
    (§ 11.3). A field whose constant-prediction loss is at or below `--deviance-floor` is
    left out of the mean. A selection set keeping a field no shipped head has (one frozen
    against another output layout) is refused when the score starts, naming the field.
- Each score is rescaled so that 0 is no better than its baseline and 1 is perfect, then
  clipped below at −1. An item with any reading of the model that is not finite scores −1, and
  the epoch log counts those readings per stratum:
  - an AUC as 2 × AUC − 1;
  - an R² and an explained deviance as they are;
  - a grid as one minus the ratio of its error to the error of predicting the grid's mean
    outcome in every cell. An error is the mean absolute difference between the predicted
    probability on a record edited into a cell and the rule's outcome for that record in
    that cell, averaged over the cell's records, then over the grid's cells.
- The stratum score is the mean of the four rescaled components, each counting equally.
- The control score is the card-disjoint stratum score weighted by `--stratum-weight`,
  plus the game-disjoint stratum score weighted by one minus it.
- A run keeps one best checkpoint, the epoch with the best control score. Encoder, trunk
  and heads are saved together from that epoch.
- `--patience` counts epochs without a new best control score. A new best copies
  `resume.pt` to `resume-best.pt`.
- A curriculum switch resets the best control score and the patience count.
- Calibration stays a reported number.

## 14.2 Selection and reporting halves

- Each probe set and the rule tests are split in two by game. The selection half feeds the
  control score. The reporting half scores the selected checkpoint.
- Each half of a probe set is at least as large as gen-2's whole probe set.
- A probe that selects training records drops repeated rows of one record. Such a probe
  is reported and never feeds a stratum score.

Balance, applied in each half of each stratum when the probe set and rule tests are
frozen, r being one balance ratio recorded in the frozen set:

- One polarity of a rule's test records holds at most r times as many records as the
  other.
- Each probe type holds at most r times the records of the smallest probe type.
- Each grid cell holds at most r times the records of the smallest cell of its grid, and
  every cell holds records. A grid that edits the same records in every cell meets this
  by construction.
- A larger side, probe type or cell is subsampled by a seeded draw.

Precision target, in each half of each stratum:

- An item is a rule test, a probe type, a grid or an output field. An item enters its
  component only when its own score's standard error on the rescaled scale (§ 14.1) is at
  most 0.1. An item left out is named in the frozen set.
- A component's standard error, √(Σ SEᵢ²) / m over its m items, is at most 0.05.
- Standard errors are computed at the freeze, before any model exists, from the records
  and their labels alone, at the worst case the labels allow. An AUC's is Hanley–McNeil's
  at an AUC of 0.5: a rule with n test records of each polarity has a rescaled standard
  error of 2 · √((2n + 1) / (12n²)), which needs n ≥ 68.
- A grid whose rule outcome is the same for every record in every cell has no error
  baseline. Its standard error is unbounded, and it is left out.
- The freeze, and `build-corpus` where it can already tell, exit 1 when a component misses
  its target, naming the stratum, half and component. `build-corpus` exits only after
  writing the corpus and its manifest.
- Training runs no separate check of the balance or the target. An epoch that meets a
  component with nothing to score, a deviance component left empty by `--deviance-floor`
  included, ends `train-effect-model` with exit 1, naming the stratum, half and component.

## 14.3 Gate 1

Gate 1 keeps the base spec's three margins and thresholds, read as follows.

- Deviance: the mean over the magnitude fields of each field's mean negative binomial
  deviance (§ 13.3), each field weighing the same. A field whose constant-prediction
  deviance in the stratum (every cell predicted at the field's mean target) is at or below
  the main checkpoint's `--deviance-floor` is left out.
- Both models' deviances are read under the main model's dispersions. Each model's deviance
  under its own dispersions is printed beside them and compared with nothing.
- Zone-outcome accuracy: balanced over the zone outcomes observed in at least 10 cells of
  the stratum.
- A margin with nothing to read is unmeasured, and an unmeasured margin fails gate 1: the
  zone accuracy with fewer than two such outcomes, the deviance with no field above the
  floor. The failure line names the reason.
- The identity baseline is the `--variant-checkpoint identity=PATH` checkpoint, trained as
  the `identity` variant on the main checkpoint's corpus (§ 15).

## 14.4 Rule tests

- A rule's test records are taken from games placed in the validation strata, from the
  records its detector finds there.
- The rule tests are frozen per curated corpus, with the knowledge-probe set, and exclude
  every rule with a confirmed Forge departure that is neither patched nor accepted (§ 4.4),
  and every rule the map does not mark `trained`. Neither kind constrains game placement
  (§ 12.4).
- Records from probe forks and interventional resolutions, and aimed records (every record
  carrying `aimed_at`, § 5.3), are not rule-test records.
- Records matching a scenario variant of polarity `other` are not rule-test records.
- Records whose outcome differs from their scenario's expected outcome, the records that
  send a scenario to review (§ 4.4), are not rule-test records.
- For each of the rule's effective outputs (§ 12.1), a rule test reads the model's
  prediction at the tag's outcome entities (§ 5.1), or at the record for an output on the
  acting ability: the probability of the scenario's outcome for a binary or categorical
  output, the expected value for a count or a delta. An output is read only where the
  record's targets define it. On a record that supervises no affected output, a per-entity
  output is read conditionally, at the entities its targets mark affected.
- A rule test's score is the AUC with which that prediction ranks the records where the
  outcome happens above those where it does not, averaged over the rule's outputs.
- A rule-test output whose mean target over the rule's frozen records differs between `fires`
  and `does_not_fire` by less than 1e-6, or that no `fires` record observes, is left out at the
  freeze and named `<rule>/<output>` in the frozen half's left-out items; the control score does
  not read it and names it in the scored half's left-out items. A rule with no output left is
  left out, and its standard error counts toward no precision target. A kept rule's standard
  error counts the records a kept output reads.
- A rule whose test records in a stratum hold one polarity only is left out of that
  stratum's rule-test component.
- For a rule whose effective outputs are all per-entity, only test records naming an outcome
  entity count. A rule with a polarity holding none is left out and named, reason
  `no outcome entity`.
- A rule whose detector finds no test record in a half is named in the frozen set as
  untested. A rule with no effective output is named untested in every half, with that
  reason.

## 14.5 New probes and measures

| probe | reads |
|---|---|
| turn and step conditions | records whose acting line, candidate or board carries a turn or step condition, with whose turn it is and the phase edited; reads the matching verdict column, the predicted outcome or branch, or the affected creature's keywords or legality; subsets for casting speed and a split-second spell on the stack |
| anthem | a record whose board holds an anthem keeping damaged creatures alive, with the anthem destroyed; reads the predicted deaths of each creature |
| combat grid, several blockers | gen-2's combat grid extended to combats with several blocked attackers |
| evasion grid, protection rows | gen-2's protection rows extended to every protection quality, from a creature type to everything |
| toughness sweep, activated damage | activated damage records read with "any target" and with "target creature" |
| board-abilities ablation | gen-2's board-abilities ablation, on gen-3 checkpoints |
| ability-slot noise | the gen-2 ablation that replaces the card blocks' ability-slot `e` with noise |
| target legality | the target-legality probe reads `target_legal` |
| gate 2's moves | each gate-2 observation's predicted move per effect, keyword present minus stripped, over its right move: the damage the carrier dealt the subject in the record's events after prevention (lifelink: everything it dealt), or 1 where the record shows the death the keyword causes or the survival it keeps and 0 otherwise, signed by the effect's direction; per effect the mean share, its standard error clustered by game and its quartiles, the combats whose right move is 0 counted apart with their mean absolute predicted move; per keyword the mean of its effects' mean shares; a report line beside each keyword's verdict, which routes nothing |
| probe diff | each damage-step probe fork joined to the observation gate 2 scored on its real combat by `mirror_of`, `probed_keyword` and `probed_entity`, in either shard order; per effect the predicted move over Forge's move, the real record's target minus the fork's on the effect's field at its subject, with the same summary as gate 2's moves, the pairs whose Forge move is 0 counted apart; per keyword the pairs and the forks left unpaired; first and double strike counted and not measured, a fork dealing both damage steps; report lines beside gate 2, which route nothing |

A run with `--relation-values off` is scored on the anthem probe and the combat grids
beside a run with the value tables on.

# 15. Operator surface

```
python scripts/rules_catalogue.py split | packets | premark | validate | status | gen3-fields

python scripts/rules_catalogue.py directed-rules
    --counts PATH                        gen-2's per-rule counts, as rule-counts writes them
    [--cards-folder DIR]                 default output/cardsfolder; names of the wording cards
    [--forge-editions-path DIR]          default ../forge/forge-gui/res/editions/; the excluded cards (§ 12.4)
    [--forge-cards-path DIR]             default ../forge/forge-gui/res/cardsfolder/; the excluded cards (§ 12.4)

python scripts/any_target_cards.py
    [--forge-editions-path DIR]          default ../forge/forge-gui/res/editions/; the excluded cards (§ 12.4)
    [--forge-cards-path DIR]             default ../forge/forge-gui/res/cardsfolder/; the excluded cards (§ 12.4)

python -m effects build-vocab
    [--surface prose|script]             default script; every line read as its script (§ 9.2)

python -m effects build-corpus
    [--forge-editions-path DIR]          default ../forge/forge-gui/res/editions/; the excluded cards (§ 12.4)
    [--forge-cards-path DIR]             default ../forge/forge-gui/res/cardsfolder/; the excluded cards (§ 12.4)

python -m effects rule-counts
    --records-dir DIR                    records to count; gen-2 or gen-3
    --output PATH                        the counts file, inside an inputs run
    [--cards-folder DIR]                 repeatable; default the gen-3 converted trees; sidecars the detectors read
    --altered-card-scripts DIR                the altered-card sidecars; an empty value reads none
    [--rules-dir DIR]                    default rules; scenarios and their detectors
    [--workers N]                        default 12, 1 to 12, never the CPU count; parallel shard readers

python -m sealed match-outcomes
    [--playability-rate P]               default 0.01; stage 1: share of decision candidates evaluated (§ 8.8)
    [--zone-candidate-rate R]            default 0.0001; share of zone candidates written, both stages
    [--plain-candidate-rate R]           default 0.001; share of plain candidates written, both stages
    [--count-dropped-events]             off; counts events arriving with no open record
    [--max-records-per-game N]           default 5000; records a game may write (§ 8.12)
    [--directed-fork-rules LIST]         default none; rule ids whose directed forks run
    [--directed-forks-per-game N]        default 2
    [--directed-fork-probability P]      default 0.25, in (0, 1]; chance a matching boundary forks
    [--outcomes-dir DIR]                 default the --effect-records directory when given; where
                                         match-outcomes.txt and cards-played.txt are appended
    [--stop-timeout SECONDS]             default 600, 1 to 3600; with --effect-records only
    [--recycle-seconds SECONDS]          default 600, 300 to 86400; with --effect-records only

python -m effects collect-coverage
    [--wording-cards PATH]               cards for the "any target" coverage round (§ 8.11)
    [--forge-editions-path DIR]          default ../forge/forge-gui/res/editions/; the excluded cards (§ 12.4)
    [--forge-cards-path DIR]             default ../forge/forge-gui/res/cardsfolder/; the excluded cards (§ 12.4)

python scripts/effect_knowledge_probes/run.py --freeze-probe-set
    --corpus DIR                         the curated corpus the selection set is frozen for
    --reports-dir DIR                    where the selection set is written, unless --probe-set-dir names another
    [--probe-set-dir DIR]                default --reports-dir

python scripts/effect_knowledge_probes/run.py --checkpoint PATH
    [--half both|selection|reporting]    default both; the selection set's halves read

python -m effects train-effect-model
    --reports-dir DIR                    where the selection set is found
    [--e-dim D]                          default 256
    [--rule-mask hard|soft]              default hard
    [--deviance-floor F]                 default 0.04; constant-prediction loss, in nats
    [--ema-epochs E]                     default 1; span of the averaged weights
    [--relation-values on|off]           default on
    [--stratum-weight W]                 default 0.5; card-disjoint share of the control score
    [--patience N]                       default 5; epochs without a new best control score
    [--prefetch-workers N]               default 5; processes preparing each step's host half
```

`collect-coverage` and `collect-altered-cards` take `--count-dropped-events`, `--max-records-per-game`,
`--playability-rate`, `--zone-candidate-rate` and `--plain-candidate-rate` as
`match-outcomes` does, the held-out coverage round included (§ 12.4).

Every command whose workers write effect records (`match-outcomes --effect-records`,
`collect-coverage`, `collect-altered-cards`, which take the two stop flags too) stops its workers at
a game end and kills its longest-running worker at every status line, as the 025 contract
specifies ([cli.md](025-ability-effect-model-gen3/contracts/cli.md) § Match worker stop
protocol).

```
python -m effects collect-altered-cards
    [--round untargeted|steered]         default untargeted (§ 8.15)
    [--forge-editions-path DIR]          default ../forge/forge-gui/res/editions/; the excluded cards (§ 12.4)
    [--forge-cards-path DIR]             default ../forge/forge-gui/res/cardsfolder/; the excluded cards (§ 12.4)
    [--altered-card-games N]                  default 2; games each altered card is played to
    [--rule-counts PATH]                 steered only, required there; the corpus's own counts
    [--steer-floor N]                    default 100; records below which a (rule, polarity) is short
    [--steer-altered-cards N]                 default 2000; altered cards per iteration, split by shortfall
    [--steer-min-gain N]                 default 1; records an iteration must add to keep a rule
    [--steer-iterations N]               default 5
    [--no-progress-rounds N]             default 3; rounds without a new game before an altered card retires
```

`--variant-volume` is removed.

`rule-counts` also lists, per rule, the carriers of § 8.15: the script files of the cards
whose lines are its tags' condition entities, with the lines its tags act through, each
with its record count. On a `playability` record the carrier is the candidate's own card
with the candidate's line, and a judged card is a carrier only through the keyword line the
rule's detector names.

`collect-altered-cards` takes `--directed-fork-rules`, `--directed-forks-per-game` and
`--directed-fork-probability` as `match-outcomes` does.

`collect-coverage` takes `--directed-fork-rules` as a label only: it runs no directed fork,
and the listed rules go to every record's `aimed_at` (§ 8.1). It refuses `--wording-cards`
beside `--only-cards`.

`combat_grid.py`, `evasion_grid.py`, `damage_grid.py` and `ladder_check.py` take `--half
reporting|selection|both` (default reporting) and `--probe-set-dir`; `combat_grid.py` takes
`--blocks one|several` (default one).

Startup validation

- `build-corpus`, `train-effect-model`, `evaluate-effect-model` and the knowledge probes
  check that every record carries `generation: 3`.
- `train-effect-model` checks that the corpus manifest carries per-rule counts, and that
  the selection set frozen for the corpus exists under `--reports-dir`, frozen against that
  corpus and unedited. A resume refuses a change to a flag that fixes the model's shape,
  `--relation-values` among them, and warns of a change to a training flag (§ 13.4).
- The freeze checks that each half of each validation stratum holds at least 300 games.
- Every collecting command checks that `--playability-rate`, `--zone-candidate-rate` and
  `--plain-candidate-rate` lie in [0, 1], and that neither candidate rate exceeds
  `--playability-rate`.
- `match-outcomes` and `collect-altered-cards` check that every rule in
  `--directed-fork-rules` has a detector, a board precondition (§ 6) and at least one
  contrasting scenario variant classified into a fork operation.
- `collect-coverage` and `collect-altered-cards` refuse to start without a holdout source
  (`--exclude-cards`, `--split-from` or `--training-corpus`).
- `collect-altered-cards --round steered` refuses to start without `--rule-counts`, or with a
  counts file holding gen-2 records.
- `train-effect-model` refuses a corpus whose manifest `subtypes` or `keywords` hold a name
  the effect predictor's closed output lists lack (a name Forge does not know), naming the missing names and the script that
  regenerates the lists.
- `evaluate-effect-model` refuses a `--variant-checkpoint NAME=PATH` whose checkpoint was
  trained as another variant than NAME, or records another corpus digest or withheld
  keyword than `--checkpoint`, naming both values.
- `train-effect-model` and `evaluate-effect-model` refuse `--cards-folder` trees whose
  sidecar digest differs from the corpus manifest's `sidecar_digest`, naming both digests.
  `evaluate-effect-model --cards-folder` defaults to the folders the checkpoint recorded.
- `encode-abilities` refuses `--variant identity` and `--variant state-only`: neither model
  reads the encoder's output.
- Every reader of the ability cache refuses a variant's cache with no stamp, or with a stamp
  naming another checkpoint hash, encoding surface, vocabulary hash or sidecar digest than
  its own, naming both values; the taxonomy cache is compared on everything but the
  checkpoint hash.

Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | a startup check failed; or, at `build-corpus` (the rule tests) or the freeze of the selection set, a validation component missed its precision target or a grid cell is empty; or, in training, a validation component had nothing to score (§ 14.2) |
| 2 | `match-outcomes` only: a sampling rate outside [0, 1], or a candidate rate above `--playability-rate` (the sealed CLI's code for a refused flag, as for the random-player flags) |

Printed output

- A collecting run prints its dropped-event counts by event type and engine phase when it
  ends, under `--count-dropped-events`.
- `rule-counts` prints, per rule, the records in which its effect happens and does not,
  split by the four sources of § 5.2.
- Each training epoch line carries each stratum's score and its components, and the
  control score; the line after it gives the control score's seconds against the epoch's
  training seconds.
- `evaluate-effect-model` prints, per stratum, the reporting half's components and score,
  each component's items and the rule tests per rule, then the reporting half's control
  score beside the checkpoint's best.
- Each training shard's line carries the pre-clip gradient norm of the key tables and of
  the value tables, beside the parameter groups' norms, read on the shard's last step as
  they are. The `predictor` group's norm still includes the tables.

# 16. Records and artifacts

| file | written | purpose |
|---|---|---|
| `rules/` | by the catalogue scripts | catalogue, triage, scenarios with their scenario variants' `script_edit` (§ 4.3), findings; formats in `rules/README.md` |
| `rules/heads/<unit>.jsonl` | by the map | per-rule verdict, missing facts, gen-3 fields, learnable after gen-3 |
| `rules/gen3-fields.json`, `rules/GEN3-FIELDS.md` | by the map's merge | gen-3's inputs, outputs, extensions and fixes |
| effect-record shards | by collection | gen-3 records, `generation: 3`, aimed records marked by `aimed_at` (§ 8.1) |
| `rules/directed-fork-rules.txt`, `rules/coverage-wording-cards.txt`, `rules/directed-fork-counts.json` | by `rules_catalogue.py directed-rules` | the rules the full collection's directed forks run for (§ 6), the cards of the wording-card coverage round (§ 8.11), and the part of the counts the list is decided from |
| curated shards | by `build-corpus` | every record carries `curation` (natural share, copies, drawn rule, drawn rules, condition and outcome entities, class weight); a protection copy is the synthetic record `<record_id>~pc<i>` (§ 12.1, § 12.3) |
| `manifest.json` | by `build-corpus` | adds per-rule counts by source (§ 5.2), the map snapshot: each tagged rule's verdict and outputs, with the map's content hash, and each rule's effective outputs (§ 12.1), per-rule budgets per polarity, the rules whose polarity halves stay unequal and unbudgeted rules (§ 12.1), one-sided conditions (§ 12.2), rules left out of a validation half, `turn_action` records left out by subkind, and the excluded cards' digest with the records dropped through them (§ 12.4), the closed subtype and keyword lists (§ 11.2, § 11.3), and each validation stratum's selection and reporting halves (§ 14.2) |
| the `rule-counts` file (`--output`) | by `rule-counts` | per-rule counts by source over a records set (§ 5.2), and per rule its carriers with the lines its tags act through (§ 8.15) |
| the altered-card tree (`--altered-card-scripts`) | by `collect-altered-cards` | altered-card scripts of both rounds, named by their script's hash, with their sidecars (§ 8.15) |
| `selection-set-<corpus digest>.json` in `--probe-set-dir` | by the freeze | per validation stratum and half: the probe items, the grid records, the rule tests and the deviance sample; the balance ratio r, each item's standard error, the items left out by the precision target and the thresholds; a content digest (§ 14.2) |
| checkpoints | by `train-effect-model` | add the relation tables, the averaged weights, the best control score, the loss denominators, the run's settings as one dict that `resume.pt` holds too (every flag that shapes the model or a step, `--rule-mask`, `--deviance-floor`, `--ema-epochs`, `--stratum-weight` and `--relation-values` included, and the altered-card tree the run read), the manifest's map content hash and the selection set's digest; record the input layout `gen-3` and a sha256 digest of every ordered name list that fixes a row or column of the model's tables (the relation types in table order (§ 10.3), every input vocabulary, each output head's fields and classes), and every loader refuses a checkpoint of any other layout, gen-1 and gen-2 included, with a different digest, recording no digest of a list, or recording its settings in another shape |
| `resume.pt` | every epoch | adds the averaged weights, the loss denominators and the best control score |
| knowledge-probe scorecards | per checkpoint | add the selection set's digest and, per stratum and half, the probes of § 14.5 and the rule tests |
| `ability-cache[.<variant>].stamp.json` in `--output-root` | by `encode-abilities`, after the variant's last cache file (removed before its first) | the sha256 of the checkpoint file, its vocabulary's encoding surface, its vocabulary hash and the sidecar digest of the `--cards-folder` trees the cache was encoded from |
| `breakdowns.csv` in `--output` | by `evaluate-effect-model` | every breakdown line's field means with the records each read, columns `check,qualifier,field,value,records`; the console prints each line's totals |

Run results land in the gen-3 record's Result section, never in this spec.
