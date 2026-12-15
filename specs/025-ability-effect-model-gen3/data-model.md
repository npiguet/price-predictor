# Data Model: Ability effect model — generation 3

**Feature**: `025-ability-effect-model-gen3` | **Date**: 2026-10-31
**Base**: [`../024-ability-effect-model-gen2/data-model.md`](../024-ability-effect-model-gen2/data-model.md),
[`../023-ability-effect-model/data-model.md`](../023-ability-effect-model/data-model.md)

Only what this feature adds or changes. Decisions cited as R1, C2, … are in [research.md](research.md).
Wire shapes are in [contracts/](contracts/).

## Rules catalogue

### Scenario (extended)

File `rules/scenarios/<unit>.json`, keys as `rules/README.md` specifies, plus:

| Field | Type | Rule |
|---|---|---|
| `detector` | `DetectorDeclaration`, `{"none": reason}` or `{"same_as": id or [ids], "reason": …}` | required on every scenario (FR-002); `same_as` names scenarios declaring a detector (FR-002b) |
| `departure` | `Departure`, optional | absent means no departure recorded |
| `variants[].operation` | `ForkOperation` or `{"unclassifiable": reason}` | required on every non-base scenario variant (FR-003) |

### DetectorDeclaration (new)

| Field | Type | Rule |
|---|---|---|
| `family` | string | a registered detector family id (R1) |
| `record_kind` | string | equals the scenario's `record_kind` |
| `outcome` | string | the observable outcome the detector looks for, in one sentence |
| `near_miss` | string | the contrasting scenario variant's outcome the detector rejects |
| `params` | object | the family's parameters (a trigger `Mode$`, a keyword, a verdict bit, an `Event$`, …) |
| `needs` | list of field names | gen-3 fields the detector reads; empty when it runs on gen-2 records |

Validation: `rules_catalogue.py validate` fails on an unknown family, on parameters the family does not
declare, and on a scenario with no `detector` form; `DetectorIndex.of` also refuses a value the
family cannot read and sets aside an untaggable declaration (FR-002c). No two scenarios of
different rules share one `(family, record_kind, params)` (FR-002b).

### Departure (new)

| Field | Values |
|---|---|
| `status` | `suspected`, `confirmed` |
| `resolution` | `unpatched`, `patched`, `accepted` (only with `confirmed`) |
| `forge_behaviour` | prose: what Forge does |
| `note` | prose |

State transitions:

```
(none) ──review keeps the disagreement──► suspected ──confirmed──► confirmed/unpatched
confirmed/unpatched ──patch on effect-record-hooks──► confirmed/patched     (rule back in rule tests, expected unchanged)
confirmed/unpatched ──accept──► confirmed/accepted                         (expected rewritten to Forge's behaviour; rule back in rule tests)
```

A rule with any scenario at `confirmed/unpatched` has no rule-test records (FR-071).

### ForkOperation (enum, new)

`pt`, `keyword`, `colour_type`, `counters`, `tap`, `life`, `replace_card`, `remove_permanent`,
`add_permanent`, `move_card`. Mirrored by the Java `ForkOperation` enum; a contract test pins both
spellings. Each is a silent edit of the fork's copy (FR-011a); none forces a choice, a target or a
timing. The one play a scenario variant may force beside its operation (FR-010b) is no operation.

### RuleMapEntry (snapshot, new)

Read from `rules/heads/<unit>.jsonl` by `build-corpus` only (R4).

| Field | Type | Rule |
|---|---|---|
| `rule` | rule id | |
| `verdict` | `trained` \| `recorded` \| `missing` \| `planned` | |
| `outputs` | list of head output names | filtered to outputs the model has |

The manifest stores `{rule → RuleMapEntry}` and `rule_map_digest`, and `effective_outputs`
(rule → the outputs of its entry at least one of its tagged records carries, in the entry's order;
`rule_output_carriage.carried_outputs`, R1). The rule mask and the rule tests read
`effective_outputs`, never `outputs`.

## Detection

### RuleTag (value object, new)

| Field | Type | Rule |
|---|---|---|
| `rule` | rule id | |
| `polarity` | `fires` \| `does_not_fire` \| `other` | from the scenario variant situation the record matches |
| `observed` | bool or null | whether the scenario's outcome happened in the record; null where no scenario of the tag's polarity can be read (a merged tag is true when any readable scenario of its polarity says so) |
| `condition` | list of entity refs | what the rule's condition reads: the carrier, the acting source and targets, the judged object (R1) |
| `outcome` | list of entity refs | where the rule's outcome falls, as the record's targets place it; empty where the outcome is an absence (R1) |
| `scenario` | scenario id | |

- A record's tags hold one `RuleTag` per rule. When several scenarios of a rule tag it, polarity is
  `fires` if any says so, else `does_not_fire`, else `other`; each role is the union of that role
  over the scenarios (R1). `entities`, both roles condition first, is where the hard mask trains
  the affected output.
- A tag whose polarity is not `other` and whose `observed` is not null, with `observed ≠ (polarity == fires)`,
  puts the record on the review list. Such a record is not a rule-test record.
- Tags are computed, never stored in collected shards. `build-corpus` stores them only through
  `curation` (below).

### RuleSource (enum, new)

`random_player` (natural, game has a random player), `forge_ai` (natural, two Forge AIs), `aimed` (record
carries `aimed_at`), `fork` (`origin` is `probe`, `forced` or `protection_fork`, whatever else the
record carries). A gen-2 record is natural.

### RuleCounts (new; `rule-counts.json` and the manifest)

```
generation: "gen-3", records: n, cut_games: n, rules: rule → { polarity → { source → count } },
declared_zero: [rule], not_countable: [rule], none: {rule → reason}, untaggable: {scenario → {rules, reason}},
same_as: {scenario → {rules, same_as: [scenario], counted_under: [rule]}}, review: [{record_id, scenario}],
carriers: rule → [{script_file, records, lines: [{key, records}]}]
```

A rule no record tags is absent from `rules` and listed in `declared_zero` when a taggable
declaration speaks for it; absent from both is not "not countable".

## Records

### EffectRecord envelope (extended)

| Field | Type | Kinds | Rule |
|---|---|---|---|
| `generation` | int, `3` | all | absent: gen-1 or gen-2 (feature 024's rule); any other value is refused |
| `aimed_at` | list of rule ids | all, aimed records only | directed fork: its registration's rules, `[rule]` or several sharing a board, a binding and an edit; `collect-coverage` / `collect-altered-cards`: the run's `--directed-fork-rules`, possibly `[]`; absent on every other record |
| `directed` | `{variant, operation}` | all, directed-fork records only | `operation` a `ForkOperation` |
| `copy_dropped` | `{kind: count}` | all, fork records only | what the copier left out of the fork's copy for want of a counterpart, by `GameCopier.NoCounterpart` kind lower-cased (`command`, `delayed_trigger`, `remembered`, `link`, `attack`, `ability`, `activation`), each count at least 1; absent on live records and on a fork whose copy left nothing out |
| `kind` | adds `turn_action` | | subkinds `draw`, `cleanup_discard`, `untap`, `phasing`, `day_night`, `lore_counter`, `game_end` (the game-end marker: one per game that ended, its last record, never withheld) |

`generation`, `aimed_at`, `directed`, `copy_dropped` are collection metadata;
`test_schema_compatibility.py` checks that flipping them leaves `SurfaceBuilder.build` unchanged.
`copy_dropped` gates nothing: a lossy fork's records are kept, trained on and counted like any
other fork's, and `validate-corpus` reports the share of fork records carrying each kind, and of
forks: the wire names no fork, so a fork is counted as the fork records alike in game, game turn
and kind of fork (a probe also by its `mirror_of`, a directed fork by its `directed`), a lower bound
on the forks taken. A `copy_dropped` that is empty or holds a count below 1 is refused.

Flag signatures added: directed fork = any kind, `interventional = false`, `fork = true`, `directed`
set; protection fork (FR-058) = any kind, `interventional = true`, `fork = true`, its cost halves
carrying `link_id` as live halves do. A forced resolution's effect half is written without a
partner, and so is a protection fork's mana record (every event `mana_produced`), as a live one is;
no flag tells the two apart.

### Snapshot (extended)

Per entity: `owner`, `role` (null on tier entities). Per card: `lines` (spell, activated, trigger,
static, replacement and keyword lines, each `{keys, kind, granted, active?, cast_with?, chosen?,
fragment?, affected?}`; a keyword line's `fragment` is the instance as Forge spells it, `affected` a
static's cards then players), `face_state`, `base_pt` (set base) and `pt_boosts`, `designations`, `x_paid`, `chosen`, `costs_paid`, `history`, `order_rank`,
`real_face` (face-down only), `printed_loyalty`, `printed_defense`, `mana_cost`, `counters` (every
named type). Per player: `speed`, `city_blessing`, `rad`, `monarch`, `initiative`, `turn_counts`,
`max_land_plays` (int, null when unlimited; beside `this_turn.lands_played`).
Global: `day_night` (`day` | `night` | null). Command zone: `floating_effects` and `delayed_triggers`
(`{source_lines, affected, remembered, duration, shield_left}`), `dungeons` (`{player, dungeon,
room}`). Extra card entities are appended to `entities` after the tiers, each with its `role`:
`library_card` (top card plus every one the events name, with position), `exiled_with`,
`mutate_component`, `last_known` (the pending event's subject, under id `L<card id>`). `refs.random`
holds the half's dice and coin flips. `refs.targets` holds every target of the acting item's chain
(root, sub-abilities, a charm's modes; an effect half: its own links' as its resolution started), and
`refs.targets_at_cast` an effect half's targets before Forge's illegal-target check (null where
unknown and on every other refs block). `granted_temporary.hidden_keywords` lists Forge's hidden
keywords. A phased-out permanent is an entity that no reader takes for a permanent on the
battlefield (702.26b); `copy_source` names what a copy copies; a
candidate's or cost half's host off the battlefield and the stack shows its acting ability's face. Gen-2's `printed`, `granted_attached` and `pt` are gone.
Relations: `links: [{from, to, type, index?}]` with the § 10.3 family names, each link written once in
its forward direction, `index` on `targets` only; the four families the reader builds (`line_of`,
`line_of_the_same_card`, `mode_of`, `has_the_same_name`) are not collected; an `affects` link ends at
a card or a player (FR-026a), and a static line's or floating effect's `affected` lists cards, then
players. Shapes as
`rules/gen3-fields.json` gives them; wire form in [contracts/record-schema-delta.md](contracts/record-schema-delta.md).

### Payload changes

| Payload | Field | Rule |
|---|---|---|
| resolution | `conditions_met: [{segment, met}]` | on every effect half: one entry per conditional clause that resolved (any parameter `SpellAbilityCondition` reads), `segment` spelled as `attributed_to`; `[]` when none |
| playability `decision` candidate | `verdict.timing`, `failed_checks: [{check, responsible_static}]`, `legal_targets` (all clauses, no cap), `land_play` | `timing = false` ⇒ a `casting_speed` entry; a land-play candidate (`land_play = true`, FR-033a) fails only `whose_turn`, `casting_speed`, `zone`, `static_prohibition` or `land_play_limit` |
| `attackers` | `anchor_attacker`, `legal_defenders`, `must_attack`, `tapped_by_attack?` | one record per creature the attacking player controls, a tapped one included; `tapped_by_attack` only when the anchor was declared; gen-2's `legal_attackers` and `forbidden` kept; no `what_if` |
| `blockers` | `must_block` | the refs of the listed creatures a requirement makes block the anchor |
| `blockers` | `forbidden[].responsible_static`, `forbidden[].responsible_own?`, `forbidden[].responsible_unresolved?`, `forbidden[].required_elsewhere?` | the static keeping the creature from blocking the anchor, else from blocking at all (`cantBlockStatic`), else the creature's own can't-block keyword line; `required_elsewhere: true` when Forge refuses the block for a requirement to block another attacker (a lure, an attacker that must be blocked if able); `responsible_own`, `responsible_unresolved` as the record-schema delta has them; a forbidden blocker no responsible line (keyed or `responsible_unresolved`), evasion, tap, can't-block keyword of its own or hidden, or `required_elsewhere` explains is `legality_membership`'s `effect` restriction (detain), which has no near miss |
| `turn_action` | `events` | |
| `turn_action` / `game_end` | `events: []`, `records_withheld` | the records `--max-records-per-game` kept out for the game; a game with no marker is cut. The marker derives no target and no detector reads it; `build-corpus` drops a gen-3 game with no marker in its shard |
| `rewrite` | `incoming_unknown?`, `buffered?`, `buffered_ran?`, `buffered_events?` | `incoming_unknown: true` when Forge could not copy the incoming event (then `outgoing` null, no in-place edit is told and `rewrite_event` reads the record on neither side); on a damage replacement that set an ability aside, its keys, whether it ran, and the events of its run, which are the record's happened events: they supervise its per-entity targets and, when non-empty, its record heads; detectors read them only as a place of their own (`emittable_events.BUFFERED`) |
| `trigger` | `fired` | true only for a trigger Forge ran; an evaluation that held and never ran writes nothing |
| resolution, mana record | `events` | `tapped`, the other events of its own payment, `mana_produced`, the events of its own sub-abilities; every one supervises the mana ability's per-entity targets |
| `combat` | snapshot at the start of the damage step | shape at the first damage event |
| `combat`, observed and probe | damage events carry `source` | the bus's `cause`, else from `assignment_choices` |
| decision candidate | `cost_after_adjustment` | the cost after Forge's cost adjustment |
| events | `pt_change.set_pt`, zone changes' `library_position`, `card_looked_at.mode`, `token_created` controller and counters, `ability_change` subjects, new `state_flag_change` flags, `damage_dealt.damage_type` and `excess`, `spell_cast.from_zone` and `without_paying`, `attached.attached_to` and `unattached.detached_from` on bus events, `destroyed`, `sacrificed` and `face_change` (FaceState `to_state`) on resolution and combat records, `player_lost` on the record the game's outcome is written in (a `LosesGame` or `WinsGame` effect half that ended the game, else the game-end record), `card_revealed.from_zone` and `card_made.to_zone` lower-cased, `choice_made.choice_kind` by API, run-parameter events read per Forge mode with signed `delta` (a loss negative) and FaceState `to_state`, `keyword_change` sorted with `hidden` on a hidden keyword's, `ability_change` from stat changes | wire shapes in [contracts/record-schema-delta.md](contracts/record-schema-delta.md) |
| resolution, effect half | `events` of a fizzled or declined spell | exactly its card's `zone_change` off the stack; `[]` on a fizzled or declined ability's half and a copy of a spell's |
| refs | `targets_on_stack`; `L<id>` in `targets_at_cast` | the targets that are spells or abilities on the stack, by their cards; a target as cast gone or a new object named as it last existed |
| links | `targets` on an effect half | the acting line's targets as cast (`refs.targets_at_cast`), not those left after the illegal-target check |
| events | `attributed_to` of a chain's damage | a damage, and every event a `DamageResolve` clause publishes, whose subject an earlier link targets carries that link's index |
| events | `name_change`, `mana_cost_change` | new types, from stat changes with no face change and no copy effect |
| `continuous` | contributions' `abilities`, `hidden_keywords`; `=` in `keywords` | layer-6 grants by line key, removals as `-key`; a static's hidden keywords; a static removing every keyword |

## Curation

### CurationAnnotation (new, curated records only)

Member `curation` on every record `build-corpus` writes (T1):

| Field | Type | Rule |
|---|---|---|
| `natural_share` | int ≥ 0 | n: copies gen-2's budgets give the record; 1 in a validation stratum |
| `copies` | int ≥ 1 | d: the record's copies written, natural and added |
| `drawn_rule` | rule id or null | set on an added copy only |
| `drawn_rules` | list of rule ids | every rule any added copy of this record was drawn for |
| `condition_entities` | list of entity refs | the drawn rule's tag condition entities, on an added copy |
| `outcome_entities` | list of entity refs | the drawn rule's tag outcome entities, on an added copy; the hard mask trains the affected output at both lists |
| `class_weight` | float ≥ 1 | the stratum's multiplier for the record's class, which weighs a validation stratum into the class mix (FR-059a); 1 on a training row |

Invariants: `copies ≤ reuse cap`, in every stratum, its one natural copy included in a validation
stratum; `drawn_rule ∈ drawn_rules`; a natural copy has `drawn_rule = null`; every copy of a record
carries the same `class_weight`. A protection copy (FR-058) is a synthetic record `<record_id>~pc<i>`
with `natural_share = 0`, its `drawn_rule` and its record's `class_weight`. A validation stratum
holds a record once, plus once per added copy, so a reader of distinct records dedupes by
`record_id` (FR-068a).

### RuleRow (new, manifest)

Per class, rule and polarity, each count split by `RuleSource`:

| Field | Rule |
|---|---|
| `available` | distinct tagged records |
| `share` | the half (or, for `other` and unbudgeted rules, none), per polarity |
| `written` | natural plus added copies |
| `added` | the copies rule budgets added; a protection copy counts toward its drawn rule only |
| `drawn` | the part of `added` whose `curation.drawn_rule` is this rule; the rest is a natural record's copy drawn for another rule it is tagged with. Outside the digest |
| `shortfall` | `max(0, share − written)`, per polarity |

### CorpusManifest (extended)

Adds `rule_counts`, `rule_map`, `rule_map_digest`, `effective_outputs`, `rules` (class → rule → polarity → `RuleRow`),
`unequal_half_rules`, `one_sided_conditions`, `unbudgeted_rules` (rule → counts), `left_out_of_half`
(stratum → half → [rule]), `turn_action_left_out` (subkind → count), `subtypes` and `keywords` (the
closed lists), `halves` (stratum → half → [game_id]), `validation_rules` (validation stratum → class →
rule → polarity → `RuleRow`), `record_flags` (class → `fork` | `interventional` | `directed` | `aimed` |
`degraded` → kept records read), `placement_thresholds` (`min_games_per_half`, `max_item_error`,
`max_component_error`, null where infinite), `keyword_definitions_digest` (sha256 of the file read, ""
without one), `decode_off_list` (`"<member> <repr of value>"` → times read outside the wire's closed
lists), `damaged_tails` ([shard path under `--records-dir`, byte] a damaged last gzip member
ended) and `join_gaps`
(`unresolved` | `undescribed` → script file → keys, `unconfigured` → source tree → keys: keys read as
no line), all three the survey's; `unsupervised_events` (kind → events no output column reads),
`code_version` (`git rev-parse HEAD`, "" outside a checkout) and `sidecar_digest` (sha256 over the
sidecars by tree, path and size), all outside the digest, as is `shards` (output stratum →
[`{name, records}`]: each shard the stratum's directory holds, by file name, with the records the
write pass put in it, sorted by name); `vocab_path` and `altered_card_scripts` hold POSIX paths
relative to the project root, absolute outside it; `cut_games` (gen-3 games
dropped whole for want of a game-end marker in their shard) is inside it; `record_flags` also counts
`runtime_only` resolutions. `rule_counts` carries `declared_zero`, `none`, `untaggable` and
`same_as` (`CatalogueStanding`). `per_stratum` counts `dropped-unsurveyed`: records past those the
survey read in their shard, a new game's or a placed game's (a shard
grown between the two passes), written to no stratum, and `dropped-cut`: the records of the cut
games, written to no stratum. Gen-3 manifests only; no gen-2 compatibility.

### Placement (new, `stratum_placement.py`)

Input: `GameCensus` (games, held-out games, random-player games, keyword-combat games, held-out text
games, per-game inventories `game → {(rule, polarity): n}` of rule-test-eligible records) and a
`PlacementRule` (gen-2's draws, the pool factor, the half minimum, the item error). Only Forge-AI
games enter the game-disjoint stratum; the card-disjoint stratum admits a held-out game, a random-player
game included, only while it resolves a held-out text and every held-out text it resolves is under the
per-text cap. Output: `GameStrata` gains `halves`, `left_out_of_half` and
`surveyed` (every game the survey saw); a game outside `surveyed` is `dropped-unsurveyed`, never
training, as is every record past the survey's count of its shard (`WriteTask.surveyed`); a game
the survey found cut in a shard is `dropped-cut` there (`WriteTask.cut`).
Deterministic for a given corpus; not stable across corpus growth (R3).

## Model

### Relation (new)

`(from_slot, to_slot, type)`, `type` an index into the frozen `RELATION_TYPES` list (M4: 31 families,
each forward and reverse, `targets` per index 0, 1, 2 and 3+; 68 types). Collated as a `(N, 4)` long
tensor `[batch, from, to, type]`. Built after context dropout and gate-2 stripping, from the record's
`links`, the four reader-built families and `[ACT]`'s `targets` and `source_of`; a line end with no
slot reads its card's, and a link to an object with no slot is dropped. `[ACT]`'s `targets`, its
target count and every card's and player's targeted bit read the targets as cast:
`refs.targets_at_cast`, else `refs.targets` where it is null; a card `refs.targets_on_stack` names
outside the stack (a permanent whose ability is targeted) is not itself targeted.

### Card slot (extended)

A sequence of named parts (`card_segments`). Subtypes and chosen creature types are id lists into one
learned embedding; each named counter is a row of a counter embedding scaled by its count and its
log1p; the subtype and counter lists are Forge's, checked in (`forge_vocabularies.py`). Keyword flags
are a multi-hot over `KEPT_KEYWORD_FLAGS` (85). Floating effects and delayed triggers the snapshot
gives no entity are card slots in the command zone, with a duration one-hot and the shield left. A
dungeon is a card slot holding the one keyword line `convert` renders for all its rooms. Every line is
an ability slot with seven flags (active, granted, granted by an effect, cast-with flag and count raw
and log1p, chosen).

### RelationEncoderLayer (new)

Parameters: stock `TransformerEncoderLayer` names plus `rel_k`, `rel_v` of shape
`(heads, relation_types, head_width)`, zero-initialized; `rel_v` a buffer under
`--relation-values off`.

### Output layout (extended)

The outputs of root § 11.2 and the § 11.3 extensions as `FieldSpec` rows (66 per-entity fields,
1,929 columns with the 565 subtypes and 203 keywords Forge knows, root § 11.3);
legality fields scored whether or not the entity was affected; a new shipped `global` head (turn-structure
changes, day/night change); the verdict head (169 columns) gains `timing`, one failed-check column per
`PlayabilityCheck`, a cost-adjustment delta per mana symbol kind (on casts only),
`resolution_outcome`, `effects_created` and `replacement_result`, each a `RecordField` with its own
mask column; created-objects slots gain counters, an other-controller bit, a kind, subtypes and
keywords. The subtype and keyword output lists are `output_vocabularies.py`, recorded in
`layout_settings`; they are every subtype and keyword Forge knows, written by
`scripts/scan_output_vocabularies.py`, and with them the head widths change only with Forge. Each count field gains a learned log-dispersion.

### WeightAverage (new)

| Field | Rule |
|---|---|
| `state` | averaged tensors of encoder, model and identity table |
| `start_step` | the run's training step count, in batches, when the average began: the first optimizer step at or past the average's start (`Curriculum.average_start`), or an epoch's end at or past it when no optimizer step has begun the average |
| `rate` | `grad_accum / (steps_per_epoch × ema_epochs)` |

### EffectCheckpoint (extended)

Adds the relation tables (inside the predictor state), the averaged weights (as the saved state),
`best_control_score`, `control_score`, `averaged`, `rule_map_digest`, `loss_denominators`,
`selection_set_digest`, each under its own key. Removes `best_val_loss`. `training_settings` is the
run's settings, the dict `resume.pt` holds under `settings`: every `TrainEffectModelConfig` field
whose metadata records it (`run_settings.setting`; `rule_mask`, `deviance_floor`, `ema_epochs`,
`stratum_weight` and `relation_values` among them), the corpus, selection-set and shard-listing
digests, the tokenizer hashes, the script-API vocabularies, `tokenizer_rules` and
`settings_shape = "one-dict"`, refused by name when another or none. It also holds
`input_layout = "gen-3"` and, from
`layout_settings()`, the relation target indices and, as `<name>_digest`, the sha256 of every ordered
name list that fixes a row or column of the model's tables (`checkpoint_layout.LAYOUT_VOCABULARIES`:
the relation types, the input vocabularies, each output head's fields and classes); any other layout,
digest or a missing digest is refused (M1).

### resume.pt (extended)

Adds `weight_average` (`state`, None until the average starts, and `start_step`), `loss_denominators`,
`best_control_score`; the stopper's state names its measure (`control_score`), and a resume file whose
stopper kept the loss is refused.

## Selection and evaluation

### SelectionSet (new; replaces the frozen probe set)

File `<probe-set-dir>/selection-set-<corpus digest>.json`, written by the freeze:

| Field | Rule |
|---|---|
| `corpus_digest` | the curated corpus it was frozen against |
| `r` | 4 |
| `halves` | stratum → `selection` \| `reporting` → [game_id] |
| `probes` | stratum → half → probe type → [{record_id, game_id, entity, label}] |
| `probe_kinds` | probe type → `binary` \| `amount` |
| `grids` | stratum → half → grid → {cells: [{cell, answers}], records: [{record_id, game_id, entities}]}; a cell's `answers` are the rule's outcome for each of the grid's records, in `records` order, one `0` or `1` a record (`"0110…"`); a cell with no `answers` is refused (`SelectionSetError`) |
| `rule_tests` | stratum → half → rule → {fires: [{record_id, game_id, entities}], does_not_fire: [...]}; `entities` are the tag's outcome entities |
| `deviance_samples` | stratum → half → [{record_id, game_id, copy}] |
| `standard_errors` | `stratum/half/component/item` → {hard, soft} for an output field, else a scalar; infinite written as null |
| `left_out` | stratum → half → component → [{item, reason}]; an untested rule's reason starts `untested`, and names a rule with no effective output as such |
| `settings` | the thresholds the freeze ran under, the grid target error and record cap included |
| `digest` | sha256 over the canonical JSON |

A grid keeps the fewest records, smallest keyed hash first, that bring its worst-case standard error
to 0.09, at most 512; the deviance sample holds every copy up to 16,384 a half. The deviance
component's items are every shipped head's output terms, the terms the loss denominators divide by:
the per-entity head's fields and the affected output, keyed by the field's name (`affected`, `damage_taken`); the
verdict head's fields, the global head's fields and the created-objects head's slot columns (each
summed over the slots) and overflow flag, keyed `<head>.<term>` (`verdict.can_play`,
`global.day_night_change`, `created_objects.count`). Their standard errors are keyed
`stratum/half/deviance/<item>`, e.g. `game-disjoint/selection/deviance/verdict.can_play`.

Invariants checked at the freeze (exit 1 naming stratum, half, component): every component's
standard error ≤ 0.05; every polarity, probe type and record-drawn grid cell within r; every grid cell
non-empty.

### StratumScore, ControlScore (new)

```
component ∈ {probes, grids, rule_tests, deviance}; each rescaled, clipped below at −1
StratumScore = mean of the four components
ControlScore = W · card_disjoint + (1 − W) · game_disjoint
```

An empty component in an epoch is exit 1 (FR-068c). Scoring the reporting half of a saved
checkpoint (`evaluate-effect-model`, the probes) is lenient: an empty component is NaN and named.
