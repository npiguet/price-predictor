# Ability effect model — design rationale

## Background

The ability effect model is a pretrained model of what each card ability does in play, together with the per-ability embeddings that training it produces. The embeddings are the point: downstream model quality has tracked the quality of the pretrained representation more than any other factor, and the current encoders learn from correlations (price, winnability counters) rather than from what abilities actually do. [`2026-05-02-deterministic-feature-reliance.md`](2026-05-02-deterministic-feature-reliance.md) traced the sealed scorer's per-card quality gap to exactly that substitution. The deliverable here is the effect model and its embeddings. Whether those embeddings then improve the scorer, the picker, or the draft agent is a separate later experiment; nothing in this design is justified by downstream win rate.

This document supersedes the training-signal, game-state, and data-collection design in the draft spec [`../specs/2026-XX-XX-game-state-delta-pretraining.md`](../specs/2026-XX-XX-game-state-delta-pretraining.md). The draft's card-representation machinery carries forward: cards as mini-sequences of ability embeddings behind a `[CARD]` token, positional indices that reset at each card, offline embedding caching, raw numeric structured features. Its training signal does not: a hand-designed 20-dimension state-delta vector, averaged over whatever states an ability happened to resolve in, is replaced wholesale below. A dated normative spec will replace the draft once this design settles.

## One factored model serves both the in-game and the deckbuilding use

An effect model is only useful during a game if it conditions on the game state: "destroy all creatures" is worth three cards against a full board and nothing against an empty one. The same model is only useful at deckbuilding or drafting time if it can be queried with no game state at all. One architecture provides both, by forcing everything the model knows about an ability through a fixed-size bottleneck:

```
ability tokens   → ability encoder  → e                (one vector per ability line)
(e, game state)  → effect predictor → predicted effect
```

The effect predictor is the in-game model. The bottleneck vector `e` is the state-free embedding, computed offline once per unique ability text and cached, exactly as the draft spec's caching scheme intends. Training against state-conditional targets is also what makes the state-free vector good. To serve the effect predictor, `e` must encode how the effect varies with state (a sweeper's value scaling with the opposing board), not merely the effect's average. An embedding trained on state-averaged deltas cannot recover that variation; the average is taken before the encoder ever sees a gradient.

The effect predictor's output lives on the entity tokens. One shared per-entity head, applied to every entity's contextualized vector, predicts what happened to that entity: zone outcome as a categorical wide enough for the real outcomes (stayed, died, exiled, bounced to hand, to library top or bottom, transformed, turned face up or down, phased out, blinked and returned as a new object, countered for stack entities), tapped or untapped, damage taken, counters delta by type, power/toughness delta with its duration, type and color changes with their duration, keywords gained or lost, control change, and attachment change. Attachment is an output field because equipping and enchanting are entire effects whose only observable outcome is the attached-to field. Players are entities too, with their own tokens, and the same head predicts their fields: life delta, cards drawn, discarded, and milled, library events (scried, surveilled, tutored, revealed, reordered), and mana delta. A Bolt to the face is then the same prediction problem as a Bolt to a creature, and player-level continuous effects (can't gain life, skip your untap step) have a home.

One readout remains on the global token: created objects, as a small fixed bank of K slots. A slot predicts a token-script identity over the converted token corpus when the created object is a scripted token (the usual case), and characteristic fields (power/toughness, type flags, keyword flags) for unscripted objects. "Two 1/1 Soldiers" and "one 4/4 Angel" must not collapse into the same count, and a Treasure must be nameable, not just describable.

Two further readouts complete the output surface. The `[ACT]` position carries the playability verdict, the cost paid, and the trigger-fired bit; questions about the acting ability read out where the acting ability sits. The per-entity head gains a legality field group that playability records supervise. Target legality is relative to the acting ability in `[ACT]`. Blocker legality is pairwise in the rules, so it is anchored: one blocker-legality record per candidate attacker, the attacker marked with the existing source flag and `[ACT]` left empty, the record-kind flag disambiguating, with per-entity legal-blocker bits relative to that attacker. Attacker legality is absolute, carried in one combat-setup record per decision point. Cardinality constraints like menace are assignment-level spec work. A legal-blocker set is a per-entity predicate, and it is where evasion keywords get their gradient.

Identity stays in the loss this way: "destroy all creatures with power 4 or greater" trains a pointwise predicate on every entity rather than an aggregate count, and every "nothing happened to this one" is an informative label. The predictions vary in number with the board; the parameters do not, because one head is mapped over the entities, the same shape as a masked-token head. The head is hierarchical, the standard treatment for sparse targets: a per-entity affected/unaffected gate first, conditional field predictions only where the gate fires. The created-objects readout is a set prediction, and whether its loss matches slots to objects or imposes a canonical order is spec work. The ability encoder pools through a `[CLS]`-style aggregation token, as the draft spec specifies; the effect predictor's gradient reaches that token directly, which is what keeps an aggregation token from degenerating. A small autoregressive event decoder stays available as an upgrade if the per-entity fields prove too coarse; the corpus stores full event lists either way, so switching output structure needs no re-collection.

## No single signal covers the corpus — abilities route to collectors by runtime trait kind

Static abilities never resolve, so a per-resolution signal gives the corpus's largest ability-line kind zero training examples. The converted corpus (33,680 files, one per card name; 34,627 face blocks) breaks down by line kind as follows; `name:`, `types:`, and metadata lines (`mana cost:`, `power toughness:`, `layout:`, `loyalty:`, `defense:`, `text:`, `draft:`) are excluded:

| line kind         |  lines | share | dominant record kind                   |
|-------------------|-------:|------:|----------------------------------------|
| `static`          | 18,932 |   29% | continuous-effect records              |
| `triggered`       | 17,429 |   26% | resolution + trigger-fire records      |
| `activated`       | 11,420 |   17% | resolution records                     |
| `spell`           |  8,753 |   13% | resolution records                     |
| `replacement`     |  3,408 |    5% | rewrite records                        |
| `option`          |  2,016 |    3% | resolution records (as the chosen mode)|
| `alternate cost`  |  1,289 |    2% | playability + cost records             |
| `planeswalker`    |    991 |    1% | resolution records                     |
| `additional cost` |    856 |    1% | playability + cost records             |
| `chapter`         |    616 |    1% | resolution records                     |
| `cost reduction`  |    256 |   <1% | playability records                    |
| `level`           |    114 |   <1% | continuous-effect records              |

Within the `static:` mass, repetition dominates: nearly half the lines are bare single-word keywords (9,312, with `flying` alone at 3,300), and only 5,085 static texts are unique. The statics problem is therefore mostly a keywords problem, and its behavioral signal comes from combat and legality rather than from anything a fork must construct.

Routing happens at runtime, by trait kind: a resolving spell, activated ability, or trigger produces a resolution record, a replacement application produces a rewrite record, a continuous static produces continuous-effect records, and combat produces combat records. The converted line is the join target for those records, not the router. A rendered line can bundle several runtime traits, so one line can legitimately receive records from more than one collector: Glorybringer's exert converts as a single `static:` line, but its observable effect is a trigger resolution, and its records are resolution records. The table is therefore an accounting of the corpus by rendered line kind with each kind's dominant record kind, and the provenance sidecar carries the exact line-to-trait mapping.

Three further record kinds fall out of machinery that already runs. Combat records cover what no ability line carries (printed power and toughness) and double as the observational bulk for the damage-step keywords; the evasion family gets its signal from playability records instead, since combat outcomes given declared blocks carry no flying gradient. Trigger-fire records supervise when a trigger fires, which resolution records alone never teach: the trigger handler already evaluates every active trigger's condition against every fired event, so logging (trigger line, event, state) with a fired-or-not label costs no extra simulation and comes with natural negatives. The negatives are subsampled to same-event-type pairs, so they are not trivially unrelated.

Playability records supervise what the rules allowed and at what price. At every decision point the AI already computes its candidate list with rejection reasons (cannot afford, no legal target, cannot play now), the legal-target sets, and the legal attackers and blockers, and the legality and cost-adjustment checks know which static forbade a block or changed a cost. Logging all of it is one line at calls that already run. Playability records are the only signal for costs, timing restrictions, summoning sickness, and the targeting restrictions of abilities that were never activated, and the cost-kind lines in the table join to them and to the cost half of activations.

Probe records shrink to the residual that observation cannot reach. All collectors share one typed event vocabulary and one game-state format, so the corpus is one schema with seven record kinds, not seven corpora. A resolution record is a linked pair (the cost record at activation, the effect record at resolution) counted as one kind. Every record kind snapshots its state context pre-event. Every record also names its kind and moment through a flag on the global token, because different kinds can present near-identical states while asking different questions.

## Resolution records: typed, attributed events replace the hand-designed delta vector

The draft's snapshot-diff design (record aggregate state before and after resolution, subtract) is replaced by attributed event logging: during a resolution, Forge knows which `SpellAbility` is resolving, so the worker records the discrete engine events that resolution causes: this creature was destroyed, that player drew two cards, this permanent became tapped. Three defects of the snapshot diff motivated the change:

- A diff loses object identity. "Opponent creatures −2" cannot say which two creatures died, so a conditional removal ("destroy all creatures with power 4 or greater") is indistinguishable from a size-2 sweep of the weakest bodies. An event list names the affected objects, and the affected objects sit in the state context, so conditionality becomes learnable.
- A diff is contaminated. Between the two snapshots, state-based actions fire and other triggers land on the stack; the diff credits all of it to the resolving ability. An attributed event is credited to its actual source.
- A diff cannot express a rewrite. The replacement-effect signal (next section) needs events as its native vocabulary anyway; using events everywhere makes all the record kinds share one target language.

A resolution record carries the ability-line reference, the state context, the chosen targets and modes, the announced values (X, kicker and other optional costs paid), and the attributed event list. Targets and announced values are part of the record because effect prediction is ill-posed without them: the same Lightning Bolt kills a creature or halves a life total depending on where it was pointed, and Fireball's effect is a function of the X its caster announced. Targets are marked as a flag on the targeted entities in the state context, and a modal spell's record attributes to the chosen `option` line rather than the parent `spell` line. Resolution-time choices the engine makes while resolving (the creature picked for an edict, search results, a chosen creature type) are recorded as inputs alongside targets and X, so the effect predictor conditions on the choice instead of having to predict Forge's policy.

The cost record carries a resolution outcome (resolved, fizzled, partially fizzled, declined, countered). A "you may" the AI declines is then distinguishable from an ability that genuinely did nothing, and a countered spell is a cost record with that outcome, not a separate record kind. Declined and countered are response and policy outcomes rather than rules outcomes, so the model conditions on them instead of predicting them. Attribution granularity is the sub-ability: Forge resolves a sub-ability chain as distinct objects with their own API types, so events attribute to the resolving link, the sidecar maps links to lines, and the root line is the fallback. Events that set up continuing effects carry a duration field sourced from the effect's parameters, so an until-end-of-turn pump and a permanent change are different targets, not the same stat delta.

Activation and resolution are two moments, and the record structure respects that. Paying costs happens at activation; the effect happens at resolution, possibly after responses. Each activation therefore writes a cost record (mana removed from the pool by color, permanents tapped, life paid, sacrifices) linked by id to the eventual resolution record. A countered or fizzled spell leaves a cost record whose outcome field says so, with no resolution partner; the missing partner is genuine signal rather than a gap. Paying three mana for nothing is a real game effect.

Resolution records are observational plus interventional. Observation only covers abilities where Forge chose to use them: a sweeper never resolves on an empty board, a burn spell is never pointed at the target the AI rejected, and a card the AI never casts (a documented Forge-AI failure category) gets no records at all. Forge's own simulation API closes the gap: `GameSimulator.simulateSpellAbility(sa, resolve)` copies the game and force-resolves an ability with chosen targets, so the collector can also record counterfactual resolutions (other targets, other modes, abilities the AI declined) on forked copies. Interventional records are flagged in the corpus metadata only. The flag is never a model input, because the model would partition its function across the flag and the interventions would stop transferring. Each intervention costs one game copy and runs under the same per-game budget discipline as probes.

Four facts shape interventional records. A fork is not a faithful copy of the live game: the copier omits the stack unless `GameSimulator.COPY_STACK` is set, and part of the this-turn history does not survive the copy. The record therefore stores the fork's own state rather than the live game's. A card the AI cannot afford is forced through forge-game's play-without-paying-mana path, because the simulator's own cost payment refuses with a sentinel score. The simulator locates the ability on the copy by matching description text with a prefix fallback, so interventions on modal spells and same-text abilities verify the match through the provenance key instead. And force-resolving drains the whole stack on the fork, so fork records attribute by bracket like everything else.

Two known approximations are accepted. Deaths from lethal damage happen in the state-based-action pass immediately after resolution, not during it. Attribution uses the bracket: state-based actions also run before any player receives priority, so nothing is pending when a resolution starts, and the pass that follows a resolution bracket belongs to that resolution. The rule is exact up to replacement and static interactions inside the same window, the corner case already accepted, and combat damage uses the combat damage step as its bracket in the same way. Separately, mana abilities never reach the stack (Forge resolves them inline on activation), but the inline path still fires the cast and resolution triggers with the ability in the parameters, so mana records ride the trigger channel with no extra hook. The bus-only stage cannot see them, because that path emits only a log string, so mana records begin when the patch lands. Mana abilities are also the most frequent event in any game and nearly deterministic, so they are capped per unique ability text, or they dominate the corpus.

## Rewrite records: replacement effects are directly observable, one application at a time

A replacement effect's whole job is to turn one event into another, and Forge exposes exactly that. The rules (CR 616) apply simultaneously-applicable replacements one at a time, the affected player choosing the order, and Forge's `ReplacementHandler` implements this faithfully: `run()` selects a single replacement, executes it against the event's parameter map, then recursively re-runs the handler on the modified event for whatever still applies. Replacements are never applied as a batch, so hooking the single-application point yields one record per replacement per event: the replacement's line reference, the incoming event, the outgoing event.

Stacked replacements attribute exactly. Hardened Scales plus Doubling Season on "put one +1/+1 counter" produces two records: Hardened Scales rewrote one counter to two, and Doubling Season rewrote two to four. Each record is a true observation of that replacement's rewrite function on the event it actually received. Order dependence (Doubling Season first yields 1 → 2 → 3 instead) is not a confound; a replacement is by definition a function of its incoming event, and different orders simply supply different incoming events. Damage prevention and redirection run through a second, non-recursive pipeline in the same handler. Both pipelines pass through one shared execution point (private, so this is one of the three patched hooks), and the hook deep-copies the parameter map before the call, because the handler's own copy is shallow and replacements mutate nested structures in place.

The training task for a rewrite record is to predict the outgoing event from the replacement's embedding, the incoming event, and the state context; the outgoing event is expressed through the same per-entity outputs (under Doubling Season, the creature carrying "incoming: CounterAdded, n=1" gets a predicted counters delta of two). The incoming event enters the model as a pending-event overlay on the entities it affects (the creature about to receive counters carries "incoming: CounterAdded, n=1"), so events-as-inputs reuse the entity machinery rather than needing a separate encoder. A rewrite whose outgoing event creates objects (a token-doubling replacement) routes its prediction through the created-objects readout, since the new objects have no entity to carry an overlay. Rewrite records take the replacement controller's perspective. Replacement text is controller-relative ("if one or more counters would be put on a permanent you control…"), so active-player framing would flip the mine/opponent tags against the text's "you". Event-modifying cards therefore need no perturbation probe: Doubling Season's converted line is a `replacement:` line, and its rewrite records already carry its full effect.

## Continuous-effect records: the layer system already attributes statics

A static ability's ongoing effect does not need a counterfactual fork to be observed, because Forge's layer system records which static changed which entity, and how. Every continuous change a static applies (power/toughness boosts, keyword changes, type and color changes) is written into per-card tables keyed by (timestamp, static id), and the continuous-effects pass stamps each entry with the applying static's id. A continuous-effect record is read straight out of those tables after a recompute: source static, affected entities, and the exact per-entity contribution, coalesced per (game, static, board state) so a stable anthem yields one record per board rather than one per recompute. The acting static's own contribution is subtracted from the input overlay for its own records: every layer-table channel it wrote is removed (boosts, granted keywords, type, color, and name changes), so the task is to predict what the static contributes to a board it is not yet applying to. Without that masking the target is readable off the overlay's boost channel, the effect predictor learns to copy input rather than read text, and the held-out numbers on the corpus's largest line kind pass vacuously. Restriction and cost statics, which change no characteristic, are covered by playability records instead: the legality and cost-adjustment checks evaluate with the responsible static in scope, so "this static forbade this block" and "this static changed this cost" log with natural negatives and no game copy.

Two source caveats shape the collector. The layer tables' column key is the static's id, and the id accessor is public, so the join is a direct id read (the applied-effect object's own ability reference is private, which does not matter). And temporary pumps write static id zero into the same tables, so until-end-of-turn effects stay attributed by the resolution bracket, not the layer tables.

## Probe records: the damage step is the one place forks are still needed

First strike, double strike, deathtouch, lifelink, trample, indestructible, wither, and infect change no legal action and no computed characteristic; their entire effect lives in what the combat damage step does. Combat records already exhibit those outcomes per entity, with the keyword sitting on the participant, so the probe is contingent: it is built only if the observational canary fails, meaning combat-trained embeddings do not separate the damage-step keywords and the fork must supply the isolated counterfactual. The probe, if needed: fork at declare-blockers after blocks are locked in, strip one keyword from one participant, and resolve the damage step on the fork. The fork branch is trained as an ordinary combat record on the perturbed state, carrying the combat kind flag; fork provenance stays corpus metadata, like the interventional flag. The diff against the real branch is an evaluation-side construct, never a training target, because a diff of a categorical zone outcome is not a value the shared head can emit. Both branches consume the AI's damage-assignment decisions, so both are seeded identically: Forge's global random source cannot be snapshotted, and the engine's own pattern is to install a seeded generator and restore the reference afterward. One copy, no turns played forward.

Probes, when built, run under a per-game budget since each costs a game-state copy. Rollout diffing stays available as a later extension for anything the damage step, the layer tables, and the playability hooks all miss, but it is not the baseline.

Printed power and toughness need no probe. P/T is not an ability and gets no embedding (it stays a raw numeric structured feature, as the draft spec already decided), and the regularity a P/T edit probe would teach is the densest fact in the corpus: every combat record and every damage event exhibits lethal damage killing and bigger bodies winning trades. Probe copies are spent on keywords instead.

## Combat records: the observational complement, nearly free

Every combat already generates attributed engine events (attacks declared, blocks assigned, damage dealt, deaths), so logging them costs no probes and no new corpus machinery. A combat record carries the declared attackers and blockers, the participants' state, and the damage-step outcome, with no ability slot. The training task predicts the outcome given the declared combat, which is rules mechanism; it never predicts the block assignments themselves, which are Forge's policy and not the modeling target. Damage-assignment choices (which blocker takes lethal damage, trample ordering) are policy too, so they are recorded as inputs exactly like resolution-time choices, and the target is the outcome given declaration and assignment. Gradient reaches the embeddings through the participants' entity representations rather than through an actor.

Combat records supervise the damage-step keyword family (first strike, deathtouch, lifelink, trample, indestructible), not the evasion family. Given declared blocks, flying changes nothing about the outcome, so flying is an input-only feature here with no discriminative gradient. Evasion's signal is the legal-blocker sets in playability records: flying's embedding is shaped by every block that was or wasn't legal against a flyer across the corpus, logged by the playability collector. Printed power and toughness earn their observational meaning here in the damage-step outcomes, alongside the damage-step keywords.

## Playability records: what the rules allowed, observed at decision points

Effect records teach what an ability does when used; nothing in them teaches when it may be used or what it costs, because an ability the AI never activates produces no record at all. Playability records close that gap for free. At every decision point the AI computes a candidate list with per-candidate verdicts and rejection reasons (cannot afford, no legal target, cannot play now), plus the legal-target sets; combat setup computes the legal attackers and blockers; and the legality and cost-adjustment checks evaluate with the responsible static in scope. Logging those, with the verdict and the responsible static where one applies, is one line at calls that already run, with no fork and no extra simulation.

The logged verdicts are the rules-level checks only: can-play, cost payability, legal-target enumeration. The AI's decision enum mixes rules with policy (cannot-afford sits next to "another time" and "life in danger"), and training on the policy half would teach Forge's opinions rather than the rules. Two engine hazards shape the collector: the AI's evaluation loop can be killed mid-verdict by its timeout thread, and the per-ability legality check installs targets as a side effect, so the logger snapshots defensively and never reuses the checked ability object. The training task predicts the rules verdict, the cost paid, and the legality sets from (`e`, state), which is also the only direct supervision the cost side of an ability gets for spells that stay in hand.

## Game state is a set of entity tokens that reuse the ability embeddings

The draft spec's `GameStateSnapshot` reduces every creature to power/toughness plus a keyword enum and every non-creature permanent to a count, which makes a 2/2 with "sacrifice: counter target spell" identical to Grizzly Bears and an opposing Doubling Season invisible. The replacement is the entity-based state encoding that game-playing systems settled on (AlphaStar — Vinyals et al. 2019; OpenAI Five — Berner et al. 2019, [arXiv:1912.06680](https://arxiv.org/abs/1912.06680)): the state is a variable-length set of entity tokens processed by a permutation-invariant transformer, which is already this project's house architecture for pools.

Each battlefield entity reuses the card representation the rest of the pipeline is built on: a `[CARD]`-style token carrying structured features plus a dynamic overlay, followed by the card's ability-embedding tokens. The overlay carries current power/toughness decomposed into base, continuous boosts, and counter contributions (Forge exposes the breakdown directly, so an anthem is visible as a boost rather than folded into one number), tapped and summoning-sickness state, damage marked, counters by type, combat status (attacking, and blocking or blocked by whom), what it is attached to, temporarily granted keywords and abilities, a face-down flag, and two role flags: targeted by the resolving ability, and source of the resolving ability. Granted keywords are read from the timestamped change tables, because "gains flying until end of turn" is otherwise invisible; the ability list shows printed text and attachments only.

Entity identity is a current-characteristics reference (card name, face, copy-source), never a bare name: a Clone, a morph, or a transformed face otherwise becomes an entity carrying the wrong abilities. The `[CARD]` structured features carry the full type line explicitly (card types, supertypes, and subtypes via the draft spec's subtype-token mean), colors, and mana value. Most effect predicates quantify over exactly these ("nonblack creature", "artifact or enchantment", "Goblin you control"), and the `types:` line is excluded from the ability lines, so nothing else provides them. The source flag matters because much of the corpus references its own source ("CARDNAME gets +1/+1", "sacrifice CARDNAME"); the resolving ability's host is always present as an entity, as a stack entity when it is a spell being cast, so its characteristics are readable even mid-cast. Entities are controller-tagged (mine vs opponent's) from the perspective of the resolving ability's controller, the same controller-relative framing the draft spec used.

Reuse closes the loop: the effect predictor evaluates an ability against a board described in the same embedding space it is training, so gradient reaches every embedding from both its actor role and its context role. Five details follow from taking the game's own semantics seriously:

- Snapshot computed characteristics, not printed ones. Forge has already applied the layer system, so an anthem's effect is visible in every affected entity's overlay.
- Attachments contribute their granted abilities to the host's ability-token list, which is literally what an aura does.
- Creature tokens and other token objects use converted token scripts: Forge's 839 token scripts are converted alongside the card corpus, so a Treasure on the battlefield is an entity with its sacrifice ability's `e`, and the created-objects readout can name token identities instead of guessing at characteristics.
- Player-scoped continuous effects with no permanent ("you can't gain life this turn") exist in Forge as command-zone effect cards; those appear as entities carrying the originating ability's `e`.
- Each player is an entity with a token of its own, carrying life total, zone sizes (hand, library, graveyard), poison and energy, the this-turn counters that common conditions read (creatures that died, spells cast, lands played), the mana state (floating mana and untapped production by color), and the same targeted flag permanents have. "Any target" is then uniform across creatures, players, and planeswalkers. The global token keeps only what belongs to the game rather than to a player: turn, phase, whose turn, priority, stack size, the combat sub-step (first-strike vs regular damage), and command-zone emblems. Without per-color mana state, "add {R}" has no visible consequence for the effect predictor to predict. Stack entities carry their own target references (a counterspell that cares what its target targets reads them), and announced per-target amounts (divided damage) and up-to-N counts are explicit inputs. Combat records, the one kind with no actor, fix their perspective as the active player's; every other kind takes its acting or owning controller's perspective.

Fidelity is tiered for unreferenced context only: any object a record references (targets, affected objects, the source) is always included as an entity with a zone attribute, whatever zone it sits in, because otherwise counterspells, discard, and reanimation would have records with no entities to predict on. Beyond that, the global token plus battlefield entities are the core tier; unreferenced stack contents (what a response is responding to) come next; unreferenced hand and graveyard contents are later tiers.

One collection principle outranks every representation choice above. The corpus stores state as data (card names plus dynamic attributes per entity), and the tensor representation is derived at training time. Every future representation change is then a code change, never a re-collection. The draft spec baked the feature vector into the corpus, which would have frozen the state design at collection time.

## New keywords are handled by expansion dropout over their definitions

A keyword token with a free learned embedding gives a new keyword nothing: it tokenizes to `[UNK]` until the stack is retrained. The fix is keyword-expansion dropout: during training, a keyword token is replaced by its definition text with probability p, so the model learns the compact token and the expanded form as the same thing; at zero-shot time, an unknown keyword is always expanded. The objections to inline expansion (long sequences, a shifted token distribution, lost compact tokens) assumed expansion was total and permanent; probabilistic expansion keeps sequences short in the common case, reserves full expansion for unknowns, and the augmentation itself regularizes. Recursion needs no special rule: keywords inside an expansion stay tokens, themselves subject to the same dropout on other samples. (The dictionary-embedding line of work, Bahdanau et al. 2017 ([arXiv:1706.00286](https://arxiv.org/abs/1706.00286)) and Dict2vec (Tissier et al. 2017), solves the same problem by computing the token's embedding from its definition; the rejected-alternatives section says why dropout-expansion won here.)

The definition text is Forge's per-keyword reminder-text template, on both surfaces: it is prose, the language the encoder speaks; it lives on the keyword enum with no card needed; and it covers every keyword, including the engine-coded minority (first strike, trample, haste) that generates no script at all. The generated implementations are captured as script text at the point CardFactoryUtil builds them, but no expansion uses them. A captured script holds only a keyword's root lines, such as Prowess's spell-cast trigger condition. It never holds the effect that line executes, so it describes less than the reminder text does ([gen-2 design record](2026-09-18-effect-model-gen2-improvements-design.md)). A keyword only exists in Forge once someone has implemented it, so either way a new set's variation-keyword arrives with a definition on day zero. Definitions reference other keywords (flying's names reach, and reach's names flying); under expansion dropout that needs no handling, since a referenced keyword is just a token that may or may not expand on some other sample.

Definitions handle day zero; behavioral data handles the ground truth. Ward's strongest semantic neighbors are the cards that spell out "whenever this becomes the target of a spell an opponent controls, counter it unless they pay {2}" without saying ward. Text similarity alone cannot find them; the surface forms barely overlap. Their rewrite and resolution records are nearly identical, and that is what pulls them together in embedding space. The two mechanisms cover each other's blind spots, so both are in the design. Retraining, when it is ever needed, is contained by the bottleneck: downstream consumers read the fixed-width `e`, so a fine-tune of the ability encoder plus a cache refresh never moves the interface.

## Mana symbols: the script separates roles structurally, and supervision provides the polarity

Earlier encoders could not tell `{R}` in a cost from `{R}` in a mana ability's effect, and nothing in their training signal ever forced the distinction. The fix has an input half and a supervision half.

Input half: on the script surface the ambiguity does not exist, because cost is a separate structured parameter (`Cost$ W T`). The boundary is syntax there, not something a small model reconstructs from a comma and a colon. The prose surface keeps the ambiguity the converter created by flattening those fields, so prose tokens carry a role tag per token (cost, effect, trigger-condition, target-spec) with a small learned role embedding added to each token embedding, the segment-embedding mechanism from BERT (Devlin et al. 2018); this is a secondary detail now that script is primary. Role embeddings beat splitting the vocabulary into `pay{R}`/`add{R}` variants because the two uses share one color identity: affinity transfers across roles, and only the polarity rides the role channel.

Supervision half: the corpus observes the two roles with opposite signs. An activation's cost record contains "mana pool −{W}, source became tapped"; a mana ability's resolution record contains "mana pool +{R}". The same symbol appears thousands of times with role-dependent consequences, so the model cannot conflate the roles without contradicting its training data. `{T}` needs no special handling at all once the state is entity-based: tapping is a visible overlay change on the source entity, and the activation's cost record captures it.

## Assembled, the model is two transformers and a cache

The whole architecture reduces to an ability encoder that runs offline (one `e` per unique ability text, cached), an effect predictor that consumes those `e` vectors at training and game time, and training-only auxiliaries hanging off both. The two figures below assemble the pieces the preceding sections defined one at a time.

```
ABILITY ENCODER — runs offline, once per unique ability text
────────────────────────────────────────────────────────────
ability line (script surface primary, prose paired) ──tokenize──► token ids
                                    │
      token embedding + position (+ role embedding        keyword tokens: replaced by their
      (table lookup)     on the prose surface)            definition text with probability p
                                                          during training; always expanded
                                                          when unknown at inference
                                    ▼
                  N transformer layers ──► contextualized tokens ──► [MLM head]†
                                                   │
                                            [CLS] pooling
                                                   ▼
                                       ability embedding e ──► [script-API head]†
                                                   │
                                  cache: one e per unique ability text
```

```
EFFECT PREDICTOR — state-conditional, kept as the in-game model
──────────────────────────────────────────────────────────
input, one token per slot (positions reset at each [CARD], as in the draft spec):

[GLOBAL]  [ACT]  [PLAYER] [PLAYER]  [CARD] e e e   [CARD] e e   ...more entities...
   │        │        │                  └── one permanent: structured features + overlay,
   │        │        │                      then its ability e's. Overlay: P/T (base /
   │        │        │                      boosts / counters), tapped, damage, counters,
   │        │        │                      combat status, attached-to, controller tag,
   │        │        │                      targeted flag, source flag, pending-event
   │        │        │                      fields (rewrite and trigger-fire records)
   │        │        └── one player: life, zone sizes, poison / energy, this-turn
   │        │            counters, mana pool + untapped production by colour, targeted flag
   │        └── the acting ability's e, plus announced values (X, kicker, modes, choices)
   └── turn / phase / priority, whose turn, stack size, combat sub-step,
       command-zone emblems, record-kind / moment flag (which question is asked)
                                    ▼
                  N transformer layers (all aggregation lives here)
                                    ▼
                  contextualized vector at every position
                      │                            │
    at each [CARD] ───┤             at [GLOBAL] ───┘
    and [PLAYER] ─────┘                   ▼
          ▼                        [created-objects head]
  [per-entity head]                K fixed slots: token-script id
  permanents: zone outcome,        (or P/T + type + keyword flags
  tap state, damage, counters Δ,   when unscripted) per slot
  P/T Δ + duration, type/color Δ,
  keywords, control, attached-to,          at [ACT] ──► [verdict head]
  legality bits (target; blocker           playability verdict, cost
  per anchored attacker)                   paid, trigger-fired bit
  players: life Δ, drawn /
  discarded / milled, library
  events, mana Δ
```

† training-only, discarded after pretraining. Everything else ships: the cached `e` vectors go to deckbuilding and drafting consumers, the effect predictor is the in-game model.

The acting ability enters through a dedicated `[ACT]` slot carrying its `e` and the announced values, while its host permanent sits among the entities with the source flag set, so "sacrifice CARDNAME" can find its own body. The same `e` vectors therefore appear in two roles at once, actor in `[ACT]` and context inside every entity, which is the loop that trains each embedding from both directions. The record kinds are input variants of this one picture, not separate models: rewrite records fill the pending-event overlay and read the same per-entity outputs (token-creating rewrites read the created-objects slots instead), trigger-fire records read the fired-or-not bit at `[ACT]` given a pending event, combat records drop `[ACT]` and put the declared combat in the overlays, continuous-effect records supervise per-entity contributions attributed to the static in `[ACT]` (with that static's own contribution masked out of the input overlay), playability records read a legality-and-cost verdict for the candidate ability in `[ACT]`, and probe records are ordinary combat records on a perturbed fork, diffed against the real branch only at evaluation time.

## Coverage and memorization are separate tail problems, and both get levers

Most unique ability texts occur exactly once in the corpus (roughly 89%: 33,625 of 37,787 unique line texts, across 66,080 lines), and coverage is far worse than deck-slot arithmetic suggests. The coverage figures below come from joining the gen-4 embedding corpus (974,028 games) to the 32,606 converted files of that run, with double-faced names split on their separator so combined win-rate rows join to per-face converted files. 4,626 files (14.2%) never appear in any deck, because pool generation samples sealed-legal sets and cards outside the rotation are unreachable by construction. Another 2,504 covered cards are never cast. Roughly a fifth of all converted files (21.9%) therefore have zero possible resolution records. Among the 24,790 converted files hosting at least one singleton text (the file, one per card name, is the coverage unit), the median is 112 casts, just under half sit below 100, and a quarter sit at zero.

Piggybacking on match generation is therefore necessary but not sufficient, and interventional forks cannot reach a card that is in no game. The fix is a coverage collector: self-play whose decks are built to exercise uncovered cards, drawn from the whole converted corpus rather than sealed-legal sets. The effect model does not care whether the deck is a plausible sealed deck, only that the card reaches play. For the in-deck-but-never-cast slice, coverage decks only create the precondition, because Forge still declines to cast those cards; deck construction therefore consults castability to spend slots on cards Forge will actually play, and the residue falls to forced interventions.

The other tail problem is memorization, and it is prevented in training, not merely measured in evaluation. For well-covered texts the effect predictor can treat `e` as a lookup key and store per-ability behavior in its own weights, and in-distribution held-out numbers then look excellent whether or not the encoder reads text; the masked-token auxiliary does not prevent this. Five levers, all cheap: `e` stays small with additive noise during training, so storing a per-text key is expensive; context ability tokens are randomly dropped, so the effect predictor cannot rely on a full-board lookup; number tokens get a monotone numeric embedding (a learned vector plus a scalar projection), so magnitudes extrapolate instead of being memorized per integer; synthetic script variants supply behavior for text no card printed, which is the one lever that adds evidence rather than removing capacity; and the identity-only baseline in the evaluation is gating. The encoder still trains from random initialization (the sealed encoder's weights carry the winnability correlations this design replaces, the argument spec 05-03 already made), the masked-token auxiliary stays as a cheap regularizer, and the held-out split is disjoint in ability text; the two sections below carry the details.

## The held-out set is built by depleting the pools, not by discarding games

A training game is drawn from a pool that never contained the held-out material, and a separate full-strength collection run supplies the card-disjoint stratum. The alternative is to collect normally and discard the games that contain held-out cards, and the arithmetic rules it out.

A game leaves training as soon as one of its records names a held-out card. Both decks together put on the order of thirty-five distinct cards into a game's snapshots, so the surviving share decays geometrically as the holdout grows:

| cards held out | games discarded | games left to train on |
| --- | --- | --- |
| 8% | 95% | 5% |
| 1% | 30% | 70% |
| 0.5% | 16% | 84% |

A recency-ordered holdout escapes that decay by coincidence. Held-out cards sit in the newest sets, and a sealed pool is drawn from a single set, so the exclusion removes the newest sets' games and touches nothing else.

Whether the stratum receives any games at all is then decided by a set choice nobody makes for that purpose. The holdout is computed over every card under `output/cardsfolder/`, while the sets that have pools are chosen at `generate-pools` for their limited-format quality. Two subsystems pick sets by unrelated criteria, and the card-disjoint stratum receives only the games where the two choices overlap. Sealed self-play is the only collector that can supply one, because coverage decks exclude held-out cards and the variant collector skips them.

An empty stratum produces a training run that saves no checkpoint. Validation over no records returns `nan`, and `nan` never compares below the running best, so no epoch is recorded as best and the early stopper fires after its patience elapses. The run logs `nan` each epoch and exits successfully having written nothing.

A thin stratum costs more, because it produces a number instead. Best-checkpoint selection, early stopping and gate 1's three margins all read that number, and a few hundred records make it noise. The run then picks its checkpoint by chance and reports a gate verdict nobody can act on.

Training therefore fails before its first epoch when the card-disjoint stratum is empty, and warns when the stratum holds fewer unique-text resolution records than gate 1 consumes.

Depletion decouples the holdout size from the training yield. No training game can contain a held-out card, so none is ever discarded, and the holdout can be 8% or 20% at no cost in games. The validation corpus is collected separately at full strength and sized for what gate 1 consumes, rather than being whatever the exclusion happens to leave behind.

The split logic itself is unchanged. `derive_split` moves a game to the card-disjoint stratum as soon as one of its records names a held-out card, so a depleted game names none and trains, and a full-strength game names several and validates. The coverage collector already excludes held-out cards from every deck it builds, so depletion makes sealed consistent with coverage rather than introducing a mechanism.

Depletion also removes a sampling bias that discarding creates. The games that survive discarding are the games where a held-out card happened not to appear, which skews training toward shorter games and toward decks that drew less deeply. A depleted pool yields an unbiased sample of the depleted format.

Depletion costs the freedom to revise the holdout. The choice is frozen into the games at collection time, so changing it invalidates a corpus that took weeks to collect and cannot be regenerated cheaply. The holdout has to be stable by construction, and that is what rules recency out: every Forge upgrade makes a different set the newest one and rewrites a recency-ordered holdout entirely.

The two corpora do differ in distribution, because removing part of a set changes what else sees play. That difference is the deployment situation rather than a confound, since a model trained before a set existed learned from a world without it.

## The holdout unit is ability text, hashed, not the card

The holdout is a set of ability texts chosen by a stable hash of the text itself, and depletion removes every card carrying one. Hashing the card name instead splits functional reprints, and the card was never what the model reads.

Searing Spear and Lightning Strike compile to the same script. A name-keyed hash sends one to the holdout and leaves the other in training, so the held-out card's text sits in the training corpus regardless. Gate 1 scores only records whose acting text appears on no training card, so those records drop out of the gate and nothing is measured wrongly. The loss is yield. The holdout slot bought no test, and under depletion a collection run also paid to remove the card.

Hashing the text holds the whole equivalence class out at once, and every held-out text then contributes to the unique-text stratum by construction.

Text was always the unit the model reads. An entity reaches the model as its computed characteristics and its ability lines' embeddings: types, colors, mana value, power and toughness, zone, counters, combat status. The card's name is in the record for joining and never enters the input, and the converter writes `CARDNAME` in place of the printed name, so the text carries no identity either.

Depletion is what makes a text-keyed split legal. A split on ability text alone leaks, because a held-out text still receives gradient when a card carrying it sits on another game's board, and again when the text auxiliaries read it. Depletion closes both channels. No card carrying a held-out text enters a training game, and the auxiliaries read the tokens of a batch built from training records.

Common text cannot be held out at all. `Flying` is printed on thousands of cards, and depleting every one of them would empty the corpus. Eligibility is capped by how many cards carry a text, which biases the holdout toward rare text. That is the population a new mechanic belongs to, and the population the unique-text stratum is made of.

A card leaves the depleted pool when any one of its lines is held out, so holding out a given share of texts removes a larger share of cards. The holdout is sized against the card count it produces rather than the text count it starts from.

Byte-identical scripts merge and paraphrases do not, so `ValidTgts$ Creature,Player` and `ValidTgts$ Any` hash apart. The unique-text filter covers that residue at the yield cost it always carried. Vanilla reprints need no handling, because a card with no ability lines produces no ability record.

Recency is neither a holdout nor a reported breakdown. Gate 1 asks whether the encoder reads a text it has never seen. A held-out text is unseen whatever its first printing, so the printing date adds nothing to that question.

The hash has to be stable across processes and machines, which rules out Python's salted `hash()` over strings. A CRC or a truncated digest of the normalized text is enough.

## The script is the primary surface; prose is the paired secondary

The converted prose line is not derived from the card's mechanism: it is the hand-written description text from the Forge script (Glorybringer's converted exert line is its static's `Description$` field verbatim). The script is the mechanism: `Cost$`, `ValidTgts$`, `Mode$`, `NumDmg$` are the predicate structure every effect record supervises. The ability encoder therefore trains on the script as the primary surface, with converted prose as the paired secondary and a paired-encoding loss pulling the two `e` vectors of one line together. The pairing loss is asymmetric (a stop-gradient on the script side, or a predictor head on the prose side): a symmetric pull adds uniform collapse pressure on `e`, and the small-noisy-`e` memorization lever would amplify that pressure rather than resist it.

Script-primary buys four things at once. Deployment needs nothing else, because every consumer of `e` evaluates real Forge cards, which have scripts on day zero. The desugared keyword definitions become directly encodable, captured as text where they are generated. Different wordings collapse to the same mechanism (a hundred paraphrases of "deal 3 damage to any target" are all `SP$ DealDamage | NumDmg$ 3 | ValidTgts$ Any`), which is exactly the equivalence class the effect model wants. And it unlocks synthetic script variants, the strongest anti-memorization and numeric-extrapolation lever available: perturb a script parameter (`NumDmg$ 3 → 2`, `ValidTgts$ Creature → Creature.OppCtrl`), load the variant as a custom card, and play or fork it for engine-ground-truth records of a text that never existed, with no prose to write. The costs are a script tokenizer that splits compound selectors (`Creature.nonDragon+OppCtrl`) compositionally and the vocabulary rebuild, both paid at the stage the build order already carries. Prose stays as the paired surface rather than being dropped, because hypothetical cards with no script remain a possible consumer and the pairing itself regularizes; until the rebuild lands, the classification head from `e` to the script's API type plus coarse parameters stands in, at a small weight so behavioral records dominate the embedding geometry.

## Training mechanics

Count-valued targets with open-ended magnitudes (damage amounts, counters, cards drawn, life) get count-regression losses in the Poisson family. Categorical heads are reserved for closed vocabularies (zone outcome), because a categorical over magnitudes cannot emit values outside its trained support and would decide the numeric-extrapolation held-out by construction. The per-entity targets are sparse, so training starts with the dense fields (zone outcome, damage, power/toughness, per-player life and cards) and adds keywords, control, duration, and attachment once those train.

The expensive part of a batch is the context: gradient reaching embeddings through their context role means re-encoding every ability on the board, and boards are dominated by repeats (basic-land mana abilities, and `flying` alone accounts for over three thousand lines). Batches therefore mix several games, group each game's records together so grouped records share boards, and encode each unique ability text once per batch. If that still exceeds the 8 GB GPU budget, the fallback is a stop-gradient cache of context embeddings refreshed on a schedule, with live gradient only through the acting ability (the momentum-encoder pattern from contrastive learning). Validation uses two splits because they answer different questions: a card-disjoint-by-newest-sets split measures generalization to unseen cards (the evaluation section says why ability-disjoint and naive set-disjoint both leak), and a game-disjoint split measures in-distribution fit and catches leakage, since records from one game share a board and are heavily correlated.

The corpus stores per-record state snapshots rather than a replayable per-game event log. A log would be far smaller, but it makes event-vocabulary completeness load-bearing (any state change missing from the stream corrupts every later reconstruction) and adds a replay step that itself needs verification. A snapshot at fifteen to thirty entities with a dozen attributes each is a few hundred bytes compressed, and delta-encoding within a game is the middle ground if size ever pinches.

Collection piggybacks on the existing match generation: instrumenting the match-outcomes workers makes every self-play match feed the effect corpus at no extra simulation cost, and the coverage collector supplies the cards match play can never reach. Sampling design is settled in the spec up front, not left as tuning: a million games yield on the order of a hundred million records dominated by mana taps and routine combat, and the 8 GB training budget sees a small fraction of them, so the mixture over record kinds and importance sampling by ability rarity decide what the model actually learns. Rarity is counted in effective games per unique text, not records: rare-text records are heavily within-game correlated (a coalesced anthem, a playability record repeated per decision point), so record-counting would replay the same boards and overstate tail coverage.

## Training reads half a corpus whose shape collection chose, so the training and validation sets become built artifacts

A training run reads a little over half the shards it is pointed at, draws from each one a class mixture that shard cannot supply, and weights records by a rarity table computed from whichever shard is resident. All three follow from FR-125, which never lets the whole corpus be in hand at once. A build step that reads the corpus once and writes a fixed training corpus and a fixed validation corpus removes all three. It also makes a sweep over architectures and hyperparameters interpretable, which is what motivates building it now: two runs that differ only in their hyperparameters have to read the same records, and today they do not.

### The mixture a batch wants is not the mixture on disk

Playability records are the only kind a batch wants less of than the disk holds, and every other kind is over-drawn to make room. Measured over the whole depleted corpus, 17.2M records in 1,398 shards:

| Record kind | Share of records | Share of a batch | Draws per record on disk |
|---|---|---|---|
| `playability` | 65.7% | 15% | 0.23× |
| `resolution` | 20.8% | 38% | 1.8× |
| `trigger` | 5.6% | 8% | 1.4× |
| `continuous` | 4.2% | 12% | 2.9× |
| `combat` | 3.2% | 20% | 6.3× |
| `rewrite` | 0.6% | 7% | 12.7× |

`plan_batch` draws with replacement from the resident shard, so an under-supplied class never runs out; it repeats. Rewrite records are seen about thirteen times as often as a uniform draw would see them, and most of what the run decompressed and parsed reaches no batch at all. What the mixture lacks is a corpus already written in its own proportions.

### Rewrite records set the size of any corpus written in those proportions

The scarcest class decides how large a mixture-proportioned dataset can be, and that class is `rewrite` by a wide margin. The corpus holds 94,419 of them against a 7% batch share, which supports a dataset of about 1.35M records; the next-scarcest class relative to its share, `combat`, would support twice that. Growing a curated corpus past a million-odd records therefore means collecting more replacement effects, not more games — a stage-three collection target rather than a curation parameter.

### A cap of 200 records per text trims the head and leaves the tail untouched

The ninetieth percentile of records per ability line is 214, so a cap in that region is the point where trimming starts to bite the head and still reaches nothing else. The distribution over 56,700 distinct ability lines, counting only the 5.2M records that name an acting line:

| Measure | Value |
|---|---|
| records per line, p50 / p90 / p99 | 28 / 214 / 863 |
| games per line, p50 / p90 / p99 | 10 / 60 / 169 |
| lines occurring exactly once | 3.1% |
| records held by the top 10% of lines | 57.7% |
| records surviving a cap of 100 / 200 / 500 | 46.8% / 63.9% / 81.8% |

The five basic lands hold the top five places at around 43,000 records each, one per game, and the next-largest entries are triggers that fire repeatedly within a single game — Faceless Butcher's 14,651 records come from 249 games. Both are what the cap is for, and both are already the subject of a coalescing rule on the collection side.

The tail is thinner than the head is fat. Lines appearing exactly once are a small minority, and the median line is observed across several distinct games. Curation does not have to protect a corpus of singletons; it has to stop a few thousand lines from crowding out fifty thousand.

### Rarity weighting reads the resident shard, and the coverage corpus inverts it

FR-086 counts effective games over the resident shard, because FR-125 leaves no point at which the whole corpus is in hand. The assumption that makes it sound is that every shard is an interchangeable sample of sealed self-play. Coverage shards are not interchangeable: they are built to be dense in the cards self-play never deals. Inside one of them a scarce card looks common, so `effective_games^(−0.5)` down-weights the records the coverage run was launched to collect. Variant shards have the same shape, every text in them being new to the corpus. A build step holds the whole corpus by construction, so it is the one place the statistic can be computed correctly, and it computes it once.

### Rarity weighting was keyed on the record id, so it never ran at all

The sampler asked for each record's ability text and was handed its record id instead. A record id is unique per record, so every key appeared in exactly one game, `effective_games^(−0.5)` returned one for everything, and every weight the sampler drew with was equal. Within-class sampling has been uniform in every run to date, and the corpus's own skew reached the model undamped.

Nothing downstream could notice. The weights exist, the sampler consumes them, the loss falls, and the method's own docstring describes the intended behaviour in detail. What the defect costs is one of the mechanisms the design leans on to decide what the model learns: the shard walk and the kind mixture were operating, and the third was not.

Keyed by the record id, the returned weights take exactly one distinct value. Keyed by the ability, an ability seen in one game weighs √50 ≈ 7.1 times one seen in fifty, which is the exponent doing what the spec asks of it. The fix is the ability text, which is what the rarity table the curated build writes is keyed on.

### A run reads half the corpus, and the corpus's growth decides which half

A run performs 720 shard reads against roughly 1,330 training shards, at the current defaults of 18 shards an epoch over 40 epochs. `epoch_shards` walks the sorted shard list rather than sampling it, so a run against an unchanged corpus is reproducible. A shard's filename begins with its collection run's UUID and shards sort by filename, so a new collection run inserts its shards at an arbitrary position and shifts the window every epoch takes.

`--split-from` already pins the two validation strata against exactly this, and any sweep has to pass it. What it pins is the exam: it carries the held-out cards and both strata's `game_id` sets forward from a source checkpoint. It does not pin the training data, because every shard collected since is one the source run never read and the later run trains on. Two runs a week apart sit the same exam having read different textbooks.

### The build step decides the split once, and the validation sets are sampled to measure rather than to teach

The build step chooses the held-out texts, finds the games that name a held-out card, and assigns every remaining game to training or to the game-disjoint stratum. It does this once, against a corpus that is not moving, and writes the answer down. A checkpoint then records which curated corpus it read instead of enumerating the games it happened to reach, and `evaluate-effect-model` checks that hash the way it already checks the vocabulary's.

Training and validation want different sampling, and building both in one pass is what makes that affordable. A training corpus is written in the mixture's proportions under a per-text cap, so every read feeds a batch and the long tail survives. A validation set built the same way would measure whatever the training distribution over-represents. The card-disjoint stratum wants one property the training corpus must not have: every held-out text present at comparable weight. Gate 1's margins are averages over that stratum, so a text carrying a tenth of its records decides a tenth of the verdict.

One join constrains what may be dropped. Gate 2 pairs a probe record to the real combat record named by its `mirror_of`, and `evaluate-effect-model` looks that partner up by `record_id`. A curation pass that selects records independently separates some of those pairs. The evaluator then finds no partner, scores nothing, and reports the keyword as under-sampled rather than as broken. Probe pairs move together or not at all. The trainer itself joins nothing — `link_id` reaches no training code, and `pairing_loss` pairs the two surfaces of one record — so only the validation build carries the constraint.

### Curation waits for the coverage run, because the tail is thin rather than absent

The build step freezes whatever it is given, so it should be given the corpus after stage two rather than during it. What stage two is still fixing is how *thinly* the tail is observed, not whether it is observed at all. The coverage run reports 19,139 of 32,869 cards satisfied and 13,730 remaining, where satisfied means fifty qualifying records; a card in the remainder usually has records, just not fifty of them.

That distinction decides how much is lost by curating early, and the answer is that the per-text cap loses nothing and the rarity table loses a little. A cap is a ceiling, so a text with four records keeps all four whichever day the dataset is built. What changes with the coverage run is how many records those texts have to offer, and a dataset built today would under-represent exactly the texts stage two exists to reach.

## Rejected and deferred alternatives

- **Repairing the snapshot-delta draft in place** (keep the 20-dim delta for stack abilities, add probes for statics, feed state in). Rejected: it repairs coverage but keeps the lossy hand-designed target and the diff contamination, which were the primary dissatisfactions, and replacements still get nothing.
- **A full world model** (serialize the whole state and train (state, ability) → next state as sequence prediction). Deferred, not rejected: it is the natural architecture for eventually learning to *play*, but it spends most of its capacity copying the large untouched share of the state, and the event-list target used here is the same objective with the unchanged state factored out. The embeddings-first lesson from earlier models says to build the representation now and the world model later, on top of it.
- **17lands data as the signal source.** Rejected: no engine internals (no events, no rewrites, no forks), and its human-play distribution is off-target for a pipeline whose objective is Forge-piloted play.
- **Total inline keyword expansion** (the draft spec's §3.2: replace every keyword with its rules text, everywhere and permanently). Rejected in favor of keyword-expansion dropout: total expansion buys the same zero-shot property at the price of long sequences, a changed vocabulary distribution, and the loss of the compact, heavily-trained keyword tokens; the probabilistic form keeps the property and drops those costs.
- **Split pay/add mana vocabulary.** Rejected for the role channel, as above: split tokens sever the shared color identity and double the mana-symbol vocabulary.
- **Retrofitting** (Faruqui et al. 2015: post-hoc nudging embeddings toward a lexicon). Rejected: it presumes pretrained embeddings to nudge and a synonym-graph-shaped lexicon; the keyword lexicon here is definitional and small.
- **A ±1 printed-P/T edit probe.** Rejected: the regularity it would teach is the densest fact in the corpus (every combat record and damage event exhibits lethal damage killing), so probe copies go to keywords instead.
- **Per-event-type count and magnitude heads** (a fixed histogram over event types per record). Rejected as the primary output: a count of Destroyed events is "opponent creatures −2" again, so the object identity that motivated events over deltas would never reach the loss. Counts survive only in the created-objects readout, the one genuinely aggregate outcome.
- **Option-space fork probes** (fork the game, strip a static, diff legal actions and characteristics). Superseded: the layer tables attribute every continuous change to its static observationally, and the legality and cost hooks log what a static forbade with natural negatives, so the same information arrives without game copies. Forks remain only for the damage-step keywords and interventional resolutions.
- **A replayable per-game event log as the corpus format.** Rejected in favor of per-record snapshots: replay makes event-vocabulary completeness load-bearing and adds a reconstruction step to verify, and snapshot sizes are manageable with within-game delta-encoding in reserve.
- **Definition-computed keyword embeddings** (the keyword token's input vector computed from its definition through the encoder, after Bahdanau et al. 2017). Superseded by keyword-expansion dropout: the same zero-shot behavior with no computed/free blending and no recursion rule, and the expansion doubles as augmentation.
- **Converted prose as the primary encoding surface.** Superseded by script-primary: the prose is the script's hand-written description, not the mechanism; every deployment consumer sees real cards with scripts; and synthetic variants and captured keyword definitions exist only on the script side. Prose remains as the paired secondary surface.
- **The AI's play verdict as the playability label.** Rejected: the decision enum mixes rules-level checks with policy judgments, and the policy half would train the verdict head on Forge's opinions rather than the rules.
- **A recency-ordered card holdout.** Rejected: every Forge upgrade makes a different set the newest one, which rewrites the holdout and invalidates a depleted corpus that cannot be regenerated cheaply. Recency is kept as a reported breakdown of the gate-1 margins instead of as the selection rule.
- **Building the card-disjoint stratum by discarding games.** Rejected in favor of depleting the pools: discarding couples the holdout size to the training yield, biases training toward the games where a held-out card happened not to appear, and leaves the stratum's size to the overlap between two unrelated set choices.
- **A corpus-wide rarity table computed at trainer startup** (one pass over the corpus before training, replacing the per-shard count). Rejected as insufficient rather than wrong: it corrects the rarity statistic and nothing else, leaving the class mixture drawing with replacement from whatever the resident shard holds and leaving the training set to change under every run. It also pays for a full corpus pass at the start of every run, which is the cost the build step pays once.
- **Relying on `--split-from` alone to make a sweep comparable.** Rejected: it pins the held-out cards and both validation strata, so the runs are scored on the same records, but the training corpus keeps growing underneath them and the later run reads shards the earlier one could not have.
- **Hashing the card name rather than the ability text.** Rejected: functional reprints compile to the same script, so a name-keyed hash holds one out and trains on the other. Those records then fail the unique-text filter and the holdout slot buys no test.

## Evaluation adds behavioral checks to the draft's intrinsic ones

The draft spec's intrinsic checks carry forward: nearest-neighbor inspection, UMAP cluster maps colored by effect category, encoder-collapse canaries. The effect corpus adds checks the draft could not express:

- Held-out effect prediction, per record kind, on the card-disjoint split: the held-out unit is the ability text, and every card carrying a held-out text is absent from the pools the training games were drawn from. A naive set-disjoint split leaks through reprints, and a text-keyed split built by discarding games rather than depleting pools leaks through the context role and the text auxiliaries. Results stratify by how much of a card's text is unique to it, with two extra held-outs: novel combinations of seen sub-abilities, and numeric extrapolation (seen effect, unseen magnitude). Metrics condition on affected entities and balance per field, because most entities are unaffected by most records and an unconditioned average sits near ceiling for any model. Every record kind also reports the `state-only` baseline as its floor: the same pipeline trained with the acting ability's embedding and every context ability's embedding masked out, leaving the board state as the only input. A record kind that scores at that floor is one where the text changed nothing the model could find.
- The encoder must beat a baseline that memorizes, and that comparison is gate 1. The `identity` baseline gives every distinct ability text its own free vector, trained directly, with no encoder reading the text at all. Everything else about the model is unchanged, so for a text it saw in training its vector is fully trained and it gives up nothing by not reading the text. For a text it never saw, that vector is untrained, and it predicts from board state alone. The gate is therefore measured on the card-disjoint split's unique-text stratum, the records whose acting text appears on no training card, because that is the only slice where the two models can differ. Averaging that slice together with texts the baseline has memorized would let any encoder pass. The margin is pinned in the spec before training starts. The same baseline is reported again on the game-disjoint split, where it is a ceiling rather than a floor: it shows what pure memorization achieves on texts both models have seen, and the encoder should come close to it. A second baseline, `taxonomy`, replaces `e` with a lookup on the script's API type (`DealDamage`, `Destroy`), which measures what reading a script's parameters adds over knowing its effect category.
- A matched real-vs-fork control bounds the intervention distribution shift: fork an ability that also resolved for real in the same game and compare predictions on the pair, since fork states are systematically odd (no stack, missing this-turn history).
- The linear-decodability battery from [`2026-08-28-encoder-preferences.md`](2026-08-28-encoder-preferences.md), run on pooled per-card `e` vectors against the gen-4 encoder: downstream consumers see `e` frozen, so what is linearly readable from it is the deliverable, and the ridge harness and feature table already exist.
- A pooled-`e` scorer smoke test: mean/max-pool a card's `e` vectors with the deterministic features into the existing `.npz` slot and re-run `train-scorer` Phase A on the same corpus. The fair variant concatenates pooled `e` with the current encoder's vector rather than swapping, because a mechanism-only vector deliberately lacks the winnability axis the scorer leans on, and a swap mostly measures that absence. Informational, not gating.
- The ward canary: cosine distance between ward and its spelled-out functional twins, which text similarity alone cannot close.
- Zero-shot keyword check: treat one implemented keyword as unknown (its token withheld from training, its occurrences always expanded to its definition) and measure effect-prediction quality on its records.
- Role-polarity probe: the model's predicted mana-pool sign for `{R}` in cost position vs effect position.
- A second model trained with no board state at all tests the claim this design rests on, which is about the embeddings rather than the predictions. An ability's effect depends on the board: three damage kills a 2/2 and leaves a 5/5 standing. A model that never sees the board can only learn each text's average effect over the boards where it appeared. This design claims that conditioning on state yields a better `e`, so the `no-state` control is compared on `e` rather than on prediction accuracy: the decodability battery, the scorer smoke test, the ward canary, and scaling calibration. The control trains from random initialization with its own encoder for that reason. Masking state at the effect predictor of the finished model instead would compare two models that share an encoder, on a task where state plainly helps, and the verdict would be known before the run.
- Scaling calibration: a sweeper's predicted deaths as a function of board size, checking that state-conditioning is actually used rather than averaged over.
- Every gate in this design gets a numeric threshold in the spec before training starts: the identity-baseline margin, the damage-step keyword-separation canary that triggers the probe, and the collapse canaries. Gated decisions without stated criteria get renegotiated after the fact.

## Feasibility of the collectors — verified in the Forge source (2026-09-04 to 2026-09-06)

All of the record kinds are implementable against the Forge codebase as it stands, and none of the feasibility-gating questions forces a design change. Each subsection below states the mechanism its collector will use and the gaps that need their own instrumentation, from reads of the sibling Forge checkout on 2026-09-04, 2026-09-05, and 2026-09-06.

### Attributed events flow through one hookable funnel

Every mutation report in Forge funnels through `TriggerHandler.runTrigger`, and its `TriggerType` argument is a closed 147-member enum, so the event vocabulary already exists rather than needing invention. The parameter maps carry the causing `SpellAbility` under `AbilityKey.Cause` for the main categories: damage, zone changes (which cover deaths, draws, exiles, and tokens entering play), counters, and taps. A second hook brackets `MagicStack.resolveStack`, where the resolving ability is readable before resolution starts; the bracket supplies attribution for firing sites that drop the cause.

The gaps have known mechanisms rather than unknowns. The causeless list is longer than a handful: `LifeLost`, `Drawn`, `Untaps`, `Destroyed`, `TokenCreated`, the whole batched-damage family, and combat damage all carry no cause. Each either has a cause-bearing sibling (`ChangesZone` for draws and deaths) or falls inside a bracket (resolution, or the combat damage step). State-based-action deaths are causally anonymous in the engine, confirming the accepted approximation; the resolution bracket attributes them (nothing is pending when a resolution starts, so the pass that follows the bracket belongs to it), and the carried patch also adds the missing cause at the `Destroyed` firing site, where the ability is in scope but currently dropped.

Continuous power/toughness and keyword changes fire no trigger at all, which is correct per the rules but makes pump effects invisible to the trigger channel. Forge's event bus fires `GameEventCardStatsChanged` for exactly this category, and the resolution bracket supplies the attribution the bus lacks. That event carries current values rather than deltas, so the collector diffs computed stats inside the bracket and coalesces the burst an anthem's recomputation causes.

Three engine details temper the hook. Mana abilities never reach the stack (they resolve inline on activation, and one AI path resolves abilities with no stack at all), but the inline path fires the cast and resolution triggers with the ability in the parameters, so mana records ride the already-planned trigger hook and need no fourth patch. `CounterAdded` fires once per counter, so counter accounting reads the batched variant. And the `Cause` parameter is polymorphic and can be overwritten by a later bulk parameter copy at some firing sites, so the logger validates its type rather than trusting it.

The patch surface is three hooks, not one: the cause-carrying trigger channel (the trigger handler is private to `Game` with no injection point), the replacement execution point (also private), and a threaded pointer for the currently resolving sub-ability, which no engine field exposes. The bus channel needs no patch at all (`Game.subscribeToEvents` is public, and the resolving root ability is readable from the stack during resolution), but only four of its event records carry a spell ability, and as a view; degraded mode on stock Forge means bracket-only attribution. The trigger funnel is also not a mutation funnel: the bus has its own large set of firing sites and some mutations report on only one channel, so the event vocabulary is the union of trigger types, bus events, and bracket diffs, with an explicit per-effect-API completeness check. The patch is carried in the sibling checkout, which this project already builds locally as a hard dependency; a bytecode agent at worker startup was considered as the no-patch alternative and rejected as a heavier moving part than the small patch set it avoids. The cost is re-applying the patches on Forge updates.

### Runtime abilities join to converted lines by printed provenance, not by line ordinal

The converter's bracket numbers cannot serve as the join key. They run one per-face counter across five mixed line kinds, keyword-derived lines are emitted first in the file but appended last in Forge's runtime lists, and the converter merges, deduplicates, and splits abilities relative to the runtime objects. The stable key is printed provenance: script file, face, trait kind, and index within that kind's slice of the face's raw trait list. Both sides can produce it.

On the runtime side, every trait object reports its printed face, intrinsic-vs-granted status, and originating keyword (`getCardState()`, `isIntrinsic()`, `getKeyword()`, `getOriginalHost()`, `isCopiedTrait()`; `getGrantorStatic()` exists only on spell abilities and does not survive copies), so granted and copied abilities resolve to the donor card's printed line. Spell copies need fallbacks of their own: the original-ability back-reference is set only for copied abilities, a Fork-style spell copy carries only a copied flag, and for granted abilities the original-host accessor returns the affected card, so the granting aura or keyword is reached through the grantor accessors instead. The sidecar key computation carries those fallbacks.

On the converter side, the change is additive: the converter already holds the exact runtime object it renders each line from, and records that provenance in a sidecar metadata file paired with each converted card rather than as inline markers, so the ability text the tokenizer sees stays unchanged. A paired metadata file matches how converted cards already pair with their `.npz` embedding files. The sidecar also absorbs the awkward cases: a line the converter built from several runtime traits carries several provenance keys, and a trait whose line was deduplicated away maps to no line at all. Normalized-text matching was considered as a no-converter-change fallback and rejected, because it silently fails exactly where the converter merged or deduplicated lines.

### Fork-and-strip probes have working precedent in Forge's own machinery

`GameCopier` copies a live game and recomputes continuous effects on the copy rather than copying them, which is the probe's exact requirement, and Forge's simulation tests exercise the full copy-edit-recompute-read sequence. The two edit types sit below the layer system (`CardState.removeStaticAbility` for ability removal, `setBasePower`/`setBaseToughness` for printed characteristics), so they survive the `checkStaticAbilities` recomputation instead of being wiped by it. Combat legality and castability are queryable on a copy through static predicates, and forge-ai, where the copier lives, is already on every worker's classpath. The copy dominates probe cost, because it re-parses every card in the game from its script; Forge's own AI tolerates tens of copies per decision, so the per-game probe budget the design assumed is the right control, not a redesign.

Three risks are real and managed. The copier has an acknowledged fidelity backlog, and its own `ensureGameCopyScoreMatches` guard run on unperturbed copies detects drift. Edits must never touch the timestamped layer tables. And Forge's global random source cannot be snapshotted (it is a `SecureRandom`), so probe branches are made deterministic by installing a seeded generator and restoring the reference afterward, the engine's own simulation pattern.

A fork differs from the live game in ways the collector has to record around. The copier omits the stack unless `GameSimulator.COPY_STACK` is set, a public mutable static that defaults to false and is process-global like the random source. Most of the this-turn history does survive the copy: life lost and gained, crime committed, lands played, and the count of spells cast. Three gaps are marked in the copier's own source, for creatures that attacked, the cast-spell list, and counters added. Fork-based records therefore store the fork's own state. Card ids are freshly assigned on the copy, so objects map through the copier's lookup, which throws on a miss, and tokens created on the fork map to nothing. Stripping a printed keyword needs an explicit keyword-cache refresh, or the has-keyword checks read stale state. Triggers are suppressed while the copier runs, so the event hook is silent during probe setup (desirable, and stated here so it isn't mistaken for a bug), and the copier's object-mapping helper throws on anything that is not a card or a player. The experimental `GameSnapshot` copier would avoid the per-card re-parse cost but ships with its static-effect handling disabled; `GameCopier` is the one to use. The AI's own seed-restore is not wrapped in a finally, so the collector's version must be, and two concurrent games in one JVM with probes on are forbidden, because the random source is process-global.

### Continuous-effect attribution is already in the engine

The per-card layer tables are keyed by (timestamp, static id) for keywords, types, colors, and names, and the continuous-effects pass writes every change with the applying static's id, so per-static per-entity attribution is a read, not an inference. Two limits verified in source: the applied-effect object does not expose its static ability, but the layer tables' column key is the public static id, so the join is a direct id read; and temporary pumps write static id zero into the same tables, which is why until-end-of-turn effects stay on the resolution bracket. For the record schema's sake, the replacement-type enum has 40 members to the trigger enum's 147.

### The factory yields a script for 75 of 202 keywords, and every keyword expands to its reminder text

Asking Forge's keyword factory for a keyword by display name and reading the traits it builds returns a script for 75 of the 202 keywords. Flying, vigilance, ward, flashback and cascade all come back with theirs. The traits have to be read inside the factory, where they are built against a host card. Reconstructing them afterwards from parsed parameter maps loses the ordering, because those maps alphabetize their keys and detach sub-abilities.

Only one of the two reasons a keyword returns nothing is permanent. The engine-coded family generates no script at any point: the ancient primitives first strike, trample, deathtouch, lifelink and haste, plus the cost-modifying kicker and convoke. The parameterized keywords are the recoverable half — afflict, annihilator, amplify, awaken, absorb build no trait from a bare name because the template needs the value the card printed. Choosing representative values per keyword class is the open question listed below, and it would move most of that group.

Reminder text is what every keyword expands to, on both surfaces. All but one of the 202 keywords carry a template, so a keyword expands to a sentence rather than to `[UNK]`.

The split is benign for the zero-shot goal. New-set variation keywords are the script-generated kind, and the engine-coded set is old, stable, and densely trained. Generated definitions do name other keywords: flying's static reads "can't be blocked except by creatures with flying or reach". Expansion dropout absorbs that, since a referenced keyword stays a token that may itself expand on other samples. Saga chapters and class levels have only per-card definitions, because their effect bodies live on the host card's variables.

## The rarest damage-step keywords set the corpus size

Gate 2 needs 200 qualifying combat records per keyword, and the eight reach that at corpus sizes more than twenty times apart. The rates below are gate 2's own qualifying records, counted with its rule over the corpus's two validation strata: the 1,000 game-disjoint games and the 5,848 card-disjoint games. The games needed are 200 divided by the pooled rate.

| Keyword | Qualifying per game, game-disjoint | Qualifying per game, card-disjoint | Qualifying per game, pooled | Games for 200 |
|---|---:|---:|---:|---:|
| lifelink | 0.432 | 0.514 | 0.502 | 400 |
| trample | 0.179 | 0.200 | 0.197 | 1,000 |
| double strike | 0.244 | 0.171 | 0.182 | 1,100 |
| deathtouch | 0.069 | 0.078 | 0.077 | 2,600 |
| first strike | 0.047 | 0.047 | 0.047 | 4,300 |
| indestructible | 0.019 | 0.037 | 0.034 | 5,900 |
| infect | 0.073 | 0.025 | 0.032 | 6,300 |
| wither | 0.011 | 0.023 | 0.022 | 9,300 |

Games are the unit to size a run in, because they are the unit an operator sets and the only one that holds still. Records per game move with the collectors installed and with their caps. A patched run writes about 410 a game against a degraded run's 54, and the extra is mostly playability records, which gate 2 never counts. About 2,600 games clears four of the eight keywords, about 6,300 clears seven, and about 9,300 clears all of them, wither included.

Wither is only reachable at all because the patched collectors see more of each game. A degraded sample of comparable size observed none. It is still the rarest, because almost no sealed-legal set prints it, and a set restriction or the coverage collector reaches it far faster than volume does.

The corpus is the run's real cost on disk, and compression is what makes an overnight run fit. A game's records are several megabytes of JSON and around 90 KB gzipped — a ratio near 50×, because the records are the same keys and the same board described over and over. The 9,300 games that clear all eight keywords are under a gigabyte compressed and tens of gigabytes without.

Three collectors repeat themselves, and all three are capped by identity rather than by sampling. Continuous effects reapply on every recompute; the AI re-asks who may block while it evaluates a combat; a Mountain taps a dozen times for the same R. In each case the repeats describe a board that did not move, so one of them carries the observation and the rest are duplication — legality records were four fifths of the corpus before coalescing and are under a third after, and mana records fell from 33 a game to under 5.

Capping by identity rather than by count is what keeps the sample varied. A count cap keeps the first N and then nothing, which concentrates a card's records in whichever games came first; keeping one per game spreads them across every game the card appeared in, from a different board each time. The mana cap is keyed on the mana produced as well as the ability, so a dual land records each colour it makes — City of Brass reached five in a single game — and "add {R} or {G}" is visible in the corpus as both.

Which activation a game keeps is drawn uniformly rather than taken first, because a land's first tap is turn one against an empty board. Taking it would have made almost every mana record describe the same early game, and the board is the one input the model conditions on — a bias worth avoiding before collection starts rather than discovering in a trained model. Reservoir sampling gives the uniform draw without knowing in advance how many activations a game will hold: the sampled records now span turns 1 to 57 with a mean near 13.

A subtler version of the same bias nearly survived. Games are seeded consecutively, and a linear congruential generator's first output is close to a linear function of its seed, so consecutive games were taking nearly the same first sampling decision — correlating the mana reservoir and the playability sample across a whole run, invisibly to any test of a single game. The seed passes through SplitMix64's finalizer before it reaches the generator.

The table extrapolates linearly, so it sizes a run rather than predicting one. The rarest keywords' rates differ between the two strata by up to a factor of three, so their figures are the least stable.

## Build order — first embeddings before full machinery

The subsystems stage so that the first `e` vectors exist and pass canaries as early as possible. Stage one needs no Forge patch at all: the event bus plus the resolution bracket, bracket-attributed resolution records and combat records, the provenance sidecar, and the trainer with per-entity heads, the script-API classification auxiliary, and keyword-expansion dropout over reminder-text definitions (a training-time augmentation needing no collector). That is enough for the nearest-neighbor, ward, and damage-step keyword-separation canaries. Combat sits in stage one because the damage-step keywords have no behavioral signal without it; the canary is scoped to that family, since evasion keywords have no combat-record gradient and their non-separation at stage one is expected, not a failure. Mana-ability records also wait for the patch, since the bus-only stage cannot see the inline mana path. Stage two is the three-hook patch set and what it unlocks (cause-attributed triggers, mana records, rewrite records, sub-ability attribution), plus playability records (which bring the evasion keywords' signal), continuous-effect and trigger-fire records, and the coverage collector for the fifth of the corpus match play never reaches. Stage three adds interventional resolutions and, only if the damage-step canary fails, the probe. Stage four is the script surface: vocabulary rebuild, the compositional script tokenizer, the asymmetric paired-encoding loss, the definition upgrade from reminder text to captured scripts, and synthetic script variants. Each stage widens the corpus without invalidating earlier records, since the record schema is fixed up front.

## Open questions

- Event-record field layout: the vocabulary is the union of trigger types, bus events, and bracket diffs; which members the corpus keeps, the per-type field normalization, and the per-effect-API completeness check are spec work.
- Multi-task balancing: sampling ratios and per-kind loss normalization across record kinds whose frequencies differ by orders of magnitude, plus per-entity target sparsity (most entities are unaffected by most records) and per-record normalization over entity count.
- Pump-effect channel details: which `GameEventCardStatsChanged` payloads reconstruct stat and keyword deltas, and how to deduplicate against the trigger channel.
- Definition synthesis parameters: representative parameter values per keyword class when instantiating definitions for expansion, and handling of keywords whose definitions exist only per card (saga chapters, class levels).
- Budgets and rates: per-game caps for interventional resolutions (and damage-step probes if built), counterfactual targets per real resolution, and sampling rates for playability and continuous-effect records, which fire far more often than the corpus needs.
- Script tokenizer design: compositional splitting of compound selectors (`Creature.nonDragon+OppCtrl`) and the vocabulary-rebuild scope.
- Coverage-deck construction: how decks over uncovered cards are assembled and scheduled so the uncovered fifth actually reaches play.
- Text-holdout eligibility: the cap on how many cards may carry a holdout-eligible text, and the share of cards the resulting holdout removes from the depleted pools.
- Validation corpus size: how many full-strength games gate 1's unique-text slice needs, and whether the full-strength run weights its decks toward held-out text the way coverage decks weight toward uncovered cards.
- Created-object slots: the K for the fixed-slot readout, the overflow rule, and the matching-vs-canonical-order loss.
- Numeric handling: the monotone number-embedding parameterization and the binning of overlay scalars.
- Gate thresholds: the identity-baseline margin on the unique-text stratum, the damage-step canary criterion, and the collapse-canary metrics.
- Per-unique-text caps: the cap schedule the curated build applies to mana abilities, ubiquitous keywords, and other high-frequency texts, set from a count over the whole corpus rather than a sample — a sample understates the head, because a line's records grow with the shards read while the number of distinct lines grows far more slowly.
- The stratum-health warning on the `--split-from` path: a checkpoint's `SplitProvenance` records the held-out cards but not the held-out texts, so `resolve_holdout` builds a holdout whose text set is empty and every `--split-from` run reports a card-disjoint stratum of zero resolution records whatever the truth. The curated path was fixed by carrying the texts on the manifest, which already had them to hand. A checkpoint has no such donor, so the fix needs both a schema addition and a recompute-from-the-cards-folder fallback for every checkpoint already on disk — without the fallback the fix would work only for checkpoints trained after it.
- Class availability is counted over every game, while the admission rate is applied only to training candidates, and the withheld games are not spread evenly over the classes. The delivered mixture therefore sits within a few percent of the requested one rather than on it. Closing the gap means counting availability over the training candidates alone, which the survey cannot do: the game-disjoint stratum is drawn after the survey has run. The manifest records the delivered mixture from the written counts, so the residual is a precision gap rather than a claim the data does not support.
- The asymmetric paired-encoding loss is specified and not wired. `pairing_loss` and the `pairing_proj` head exist in the model and nothing calls either; `SurfaceBatcher` encodes one surface per batch and never the pair. A stage-four run therefore trains on script alone, so the property prose was kept for — a hypothetical card with no script still landing near the right place, because its prose encoding was pulled toward the script one — does not hold, and the regularization the pairing was also meant to provide is absent. Deployment is unaffected: every consumer of `e` reads the offline cache, and every real Forge card has a script.
- Curated corpus size and rebuild policy: how many records the training corpus should hold so a run sees each one a few times rather than hundreds, and what obliges a rebuild once collection appends to the raw corpus again.
- Context-gradient strategy: live re-encoding with in-batch dedup vs the stop-gradient context cache, decided by what fits the 8 GB budget.
- Subword fallback: whether the tokenizer gains a subword fallback for new-set nouns (subtypes, token names) that currently become `[UNK]`.

## Outcome / Result

The effect model does not ship, and gate 3 is what stops it. The model reads ability text: on unseen texts it clears each of gate 1's margins against the identity baseline, the narrowest at nearly twice its threshold. Its embeddings are spread out, but one direction holds too large a share of their variance, and that is one of gate 3's two canaries. Gate 2 blocks nothing; it passes two keywords and routes the other six to a probe because the evaluation population holds too few of their combats.

Five models are compared below. Each trained on the curated corpus under `output/effects/corpus/`, on the script surface, with the same split and seed. An epoch is one pass of the training schedule. A run keeps the checkpoint of its best epoch, the one with the lowest card-disjoint validation loss.

| Model | What gives each ability its vector `e` | Epochs run | Best epoch |
|---|---|---|---|
| full | the ability encoder, reading the script | 40 | 39 |
| identity | a free learned vector per ability text, so it can only recall texts it trained on | 36 | 34 |
| taxonomy | a hash of the script's API type and parameter keys, with no parameter values | 26, stopped early | 21 |
| state-only | nothing: every ability vector is zeroed, so it predicts from the board state alone | 28, stopped early | 23 |
| no-state | nothing: the board state and every ability vector are zeroed, leaving only the record kind | 28, stopped early | 23 |

Gate 1 compares full against identity. The taxonomy and state-only baselines are compared with full on validation loss and per field, and neither feeds a gate. The no-state baseline was meant to read the acting ability's text without the board, and it read neither.

### Gate 3 blocks shipping on its concentration canary, and every other blocking figure passes

Gates 1 and 3 block shipping and gate 2 never does. Of the five blocking figures, only the share of variance on the top principal component misses its threshold.

| Gate | Figure | Threshold | Value | Result |
|---|---|---|---|---|
| 1 | affected-gate F1 gain over identity | ≥ 0.05 | +0.2023 | pass |
| 1 | zone-outcome accuracy gain over identity | ≥ 0.05 | +0.0910 | pass |
| 1 | Poisson deviance reduction against identity | ≥ 5% | 58.1% | pass |
| 3 | mean pairwise cosine | ≤ 0.5 | 0.152 | pass |
| 3 | top principal component's share of variance | ≤ 30% | 40.0% | fail |

### The encoder predicts unseen ability texts far better than a model that can only memorize them (gate 1)

All three of gate 1's margins pass. The deviance reduction clears its threshold by the widest factor, the F1 gain by the next widest, and the zone-outcome gain by the least, at nearly twice its threshold.

Gate 1 is scored on the gate-one slice: 17,764 resolution records from card-disjoint games whose acting ability text is held out, covering 342 unique texts. None of those texts appears anywhere in the 781,612 training records. The identity baseline therefore holds only an untrained vector for every one of them, and predicts from the board state alone. The gap between the two models on this slice is what reading the text is worth.

Each figure measures a different part of the prediction:

- The affected gate is the per-entity yes/no prediction of whether the ability changed that entity at all. F1 is the harmonic mean of its precision (the share of predicted "affected" that were affected) and its recall (the share of affected entities it flagged).
- Zone-outcome accuracy is the share of correct predictions of where an entity ended up: stayed, died, exiled, returned to hand, and so on.
- Poisson deviance is the error measure for the count fields (damage, counters, cards drawn, life), playing the role squared error plays for continuous values. The figure is the relative reduction of the full model's deviance against identity's.

### The embeddings are spread out, but three directions hold four fifths of their variance (gate 3)

The vectors are not collapsed onto a point. Two random ability vectors are nearly orthogonal on average, far inside the cosine canary's threshold. The spread is concentrated in a few directions instead. Principal components are the orthogonal directions of the 64-dimensional space ordered by how much of the vectors' spread each one holds. The first carries 40%, and the first three together carry 80%.

| Principal component | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Share of variance | 40.0% | 25.0% | 15.3% | 6.3% | 4.7% |

Gate 3 is measured over one vector per unique script text in the embedding cache under `output/effects/abilities/`: 39,260 texts from the converted cards and token scripts. The perturbed-variant texts are left out because the shipping cache serves only real card and token lines. The cache is built with every known keyword replaced by its definition, so a keyword line here is measured as its definition's encoding, not as the keyword token the effect predictor mostly trained on and gates 1 and 2 score. The [gen-2 design](2026-09-18-effect-model-gen2-improvements-design.md) measures how far that moves the vectors. The second component alone holds a quarter of the variance, so the space is concentrated along more than one direction rather than along a single stray one.

### Nine directions hold all the variance the encoder uses

The 64-dimensional vector varies along nine directions, and the other 55 hold about a thousandth of its variance between them. The spread along the tenth direction is a twenty-fifth of the spread along the first. The participation ratio, the number of equally-weighted directions that would give the same concentration, is 3.9. The full tables, the texts at the ends of each direction and every probe below are in `output/effects/reports/embedding-probes-20260919/`, produced by the scripts in `scripts/effect_embedding_probes/`.

| Principal component | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10–64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Share of variance | 40.0% | 25.0% | 15.3% | 6.3% | 4.7% | 3.5% | 2.5% | 1.7% | 0.8% | 0.1% |
| Standard deviation along it | 30.6 | 24.3 | 19.0 | 12.1 | 10.5 | 9.0 | 7.7 | 6.4 | 4.4 | ≤ 1.2 |

Every figure from here to the gate-2 section is measured over one vector per unique script text: 39,260 texts from the converted cards and token scripts. The perturbed-variant texts are left out because they have no card to describe. These vectors come from the same cache as gate 3's, so each keyword line among them is its definition's encoding.

The encoder's training noise does not limit the space. Training adds Gaussian noise with a standard deviation of 0.05 to each coordinate of `e`. Over 64 coordinates the noise has an expected length of about 0.40. The vectors average a length of about 53, so the noise moves a vector by under a hundredth of its length, about 0.75%.

### Each direction separates two kinds of observed outcome, and the API types are spread along it

Every one of the nine directions contrasts two kinds of outcome that the effect predictor predicts. The evidence is each ability text's effect profile: its training-corpus resolutions summarized as the share that drew a card, dealt damage, removed a creature and so on, plus the share of affected entities that belong to the opponent. The table gives, for each direction, the texts at its two ends and the profile statistics most correlated with it. Each correlation weights a text by n/(n+5), where n is its number of resolutions, so a text seen once counts for little.

| Direction (share) | Texts at one end | Texts at the other end | Most correlated observed statistics |
|---|---|---|---|
| 1 (40%) | mana abilities, draw, scry, discard | myriad and haste grants, threaten effects, token and copy triggers | card drawn +0.51; token created −0.32 |
| 2 (25%) | lifelink grants, life gain, damage | lands put onto the battlefield, returns from the graveyard, modal spells | life changed +0.47; any zone change −0.45 |
| 3 (15%) | destroy and sacrifice | temporary keyword and ability grants, animation | token created −0.42; permanent to graveyard −0.32; power or toughness changed +0.27 |
| 4 (6%) | mana doubling, granted mana abilities | "target opponent discards" | card discarded +0.35; mana produced −0.22 |
| 5 (5%) | tutors, card draw, static power boosts | counterspells, edicts | share of affected entities on the opponent's side +0.52 |
| 6 (3.5%) | shroud grants, alternative costs | static +N/+N from auras, equipment and thresholds | static toughness boost +0.49 |
| 7 (2.5%) | "each player" wheels and mass bounce | saga chapters, counter triggers | counters changed +0.42; life changed −0.31 |
| 8 (1.7%) | damage to each creature | counters other than +1/+1 | damage dealt −0.47; counters changed +0.40 |
| 9 (0.8%) | combat keywords, mana abilities | assorted triggers | mana produced −0.30 |

The script API type places texts along these directions without defining them. The API type is the first word of the script and names the Forge effect the line runs. On its own it explains 47% of the first direction's variance and between 29% and 55% of each of the other eight. Subtracting each API type's mean vector leaves 53% of the variance. The principal directions of that residual are the full space's own: each lies within 23 degrees of its counterpart. The differences between two `Pump` texts therefore run along the same axes as the difference between `Pump` and `Draw`.

The API types' positions along the first direction order them by outcome. `Mana` and `Draw` sit furthest toward the card-flow end, and `Untap`, `CopyPermanent` and `Token` furthest toward the other. The target does not move a text along it: `DealDamage` aimed at a creature and at any target differ by a fifth of a standard deviation.

| Script API type | Unique texts | Mean position on direction 1 (SD units) |
|---|---:|---:|
| `Mana` | 822 | +2.05 |
| `Draw` | 1,712 | +1.67 |
| `Scry` | 171 | +1.58 |
| `Discard` | 453 | +1.04 |
| `GainLife` | 648 | +0.82 |
| `PutCounter` | 1,915 | +0.70 |
| `DealDamage` | 1,667 | +0.20 |
| `ChangeZone` | 3,521 | 0.00 |
| `Pump` | 3,108 | −0.66 |
| `Token` | 2,341 | −0.89 |
| `CopyPermanent` | 208 | −1.10 |
| `Untap` | 283 | −1.20 |

No direction follows a property unrelated to what the ability does. The acting card's mana value, colours and types, the text's length and how often it acts in the training corpus each explain at most 6% of any direction's variance. Whether the text is held out explains none.

### The API type explains under half of the space, and the words of the text explain four fifths

The embedding holds much more than the API type, and almost all of it is carried by which words the text contains. Each row of the table is a ridge regression from a set of features to the vector. R² is the share of variance it predicts out of fold, with the texts split into five folds by carrying card so one card's texts never sit on both sides. The parsed script features are what a parser reads off the script: API type, line kind, trigger or static mode, target type, parameter-key presence, cost, stated amounts, who is named, duration and length.

| Features | R² of the whole space |
|---|---:|
| API type | 0.46 |
| + line kind | 0.47 |
| + every parsed script feature | 0.59 |
| + the acting card's types, mana value and colours | 0.60 |
| + held-out status and corpus frequency | 0.60 |
| which words appear, anywhere in the text | 0.82 |
| which words appear, description parameters removed | 0.72 |
| which words appear, description parameters only | 0.67 |

The three word rows predict the scores on the nine directions, which hold 99.9% of the variance. A description parameter (`SpellDescription$`, `TriggerDescription$`, `Description$`) carries the card's rules text inside the script. That English alone predicts two thirds of the embedding. A trigger line names the ability it runs only by an SVar label such as `Execute$ TrigDraw`, so for a trigger the description is the only place the effect is spelled out.

The encoder cannot recover what the script line does not show. A modal spell's line lists its modes by SVar label only (`Choices$ DBDmgC,DBDmgP | SP$ Charm`), and 26 such charms share one vector.

### The encoder keeps what changes the outcome and drops engine bookkeeping, costs and amounts

The encoder keeps the parameters that change what happens and discards the ones that only steer Forge. The table compares linear probes from the full model's vectors with the same probes from the taxonomy baseline's. The taxonomy vector is a hash of the API type and the set of parameter keys, so it holds every key's presence and no value. AUC is the probability that a text with the property scores above one without it, and 0.5 is chance. Every text is used, and a text lacking the property is labelled as lacking it.

| Property | Metric | full | taxonomy |
|---|---|---:|---:|
| API type (113 classes, largest 9%) | accuracy | 0.64 | 0.96 |
| line kind (largest class 36%) | accuracy | 0.68 | 0.93 |
| outcome keys: `AddPower`, `Produced`, `NumDmg`, `TokenScript`, `KW` | AUC | 0.98–1.00 | 1.00 |
| engine keys: `AILogic`, `Planeswalker`, `SorcerySpeed`, `OptionalDecider`, `StackDescription` | AUC | 0.67–0.74 | 1.00 |
| cost includes `{T}` | AUC | 0.78 | 0.96 |
| cost includes a sacrifice | AUC | 0.74 | 0.92 |
| lasts until end of turn | AUC | 0.97 | 0.92 |
| names the opponent | AUC | 0.82 | 0.81 |
| text is held out | AUC | 0.49 | 0.52 |
| damage amount | R² | 0.34 | 0.55 |
| mana in the activation cost | R² | 0.06 | 0.33 |

The API types the full model's probe confuses are the ones that do the same thing. A mass version is read as its single-target version, a copy as a token, and a steal as a pump.

| API type | Read by the full model's probe as | Share of its texts |
|---|---|---:|
| `ChangeZoneAll` | `ChangeZone` | 81% |
| `DestroyAll` | `Destroy` | 74% |
| `CopyPermanent` | `Token` | 63% |
| `GainControl` | `Pump` | 45% |
| `PumpAll` | `Pump` | 37% |

The nearest neighbours of well-known lines group the same way. The keyword line *Vigilance* sits beside the static abilities that grant vigilance, which have a different API type. *Annihilator* sits beside Murder. Both keyword lines are read off the cache, where each is encoded as its reminder text. *Vigilance* there is "Attacking doesn't cause this creature to tap."

Amounts are the clearest loss. Lightning Bolt's nearest neighbours are the same sentence with 1, 2, 4, 5, 6, 7, 10 and X damage, all at a cosine similarity of at least 0.997. Within one API type, the full model predicts the damage amount less well than the taxonomy baseline, which sees only which keys are present. Power and toughness changes are the only amounts it reads as well as the key set gives them.

### A non-linear read of the embedding predicts observed effects better than the parsed script does

The embedding predicts what an ability was observed to do better than any feature set a parser reads off the script, once the probe may be non-linear. The effect predictor reads `e` through a transformer, so a linear probe understates what the predictor can use. The table gives the median, over 90 profile statistics, of each probe's out-of-fold R², weighted by n/(n+5).

| Input | Linear ridge | Boosted trees | 20 nearest neighbours |
|---|---:|---:|---:|
| full model's `e` | 0.21 | 0.57 | 0.55 |
| taxonomy baseline's `e` | 0.21 | 0.40 | 0.35 |
| API type alone | 0.28 | — | — |
| every parsed script feature | 0.45 | 0.51 | — |

With boosted trees the full model's vector beats the taxonomy vector on four statistics in five, and the parsed script features on two in three. Its largest margins are on outcomes the text states in words but no parameter key records.

| Observed statistic | full `e`, boosted trees | parsed features, boosted trees |
|---|---:|---:|
| share of resolutions that looked at library cards | 0.81 | 0.56 |
| share that discarded a card | 0.79 | 0.53 |
| share that returned a permanent to hand | 0.64 | 0.25 |
| share that tapped the controller's own permanent | 0.62 | 0.25 |
| entities a static ability touched | 0.64 | 0.13 |
| share of activations that sacrificed as a cost | 0.20 | 0.94 |
| share of activations that tapped as a cost | 0.19 | 0.94 |
| share of resolutions that countered a spell | 0.54 | 0.92 |

The embedding loses on costs and on counterspells. A parser reads an activation's cost directly from `Cost$` and a counterspell from its API type, and the embedding keeps too little of either to recover them. The space therefore encodes what an ability does when it resolves: which cards move where, whose life and resources change, and which permanents gain or lose what. The API type is the largest single clue to that, and the encoder groups the types by outcome rather than by name.

### Gate 2 passes lifelink and double strike, and the model has learned the second hit of double strike but not the first strike

Lifelink passes with near-perfect agreement and double strike passes above the threshold. The six other keywords are routed to a probe as under-sampled. No keyword is routed for disagreeing.

Gate 2 checks whether the model uses a keyword, not whether it generalizes to unseen text, so it runs on the combat records of the 1,000 game-disjoint games. A record qualifies for a keyword when that keyword's carrier is in a combat where the rules make the keyword change the outcome, for example a lifelinker dealing damage. The evaluator builds each qualifying record twice in one batch: once as collected, once with the keyword removed from the carrier's model input. For each field the rules say the keyword moves, it checks whether the prediction moves in the rules' direction. A record agrees only when every field scored on it moves correctly. A keyword passes with at least 200 qualifying records and at least 70% of them agreeing, and fewer than 200 routes it to a probe whatever its agreement.

The per-field percentages are the share of records scoring that field where the prediction moved the rules' way. Removing a keyword's token always perturbs the prediction a little, so a field the model ignores moves either way about equally often. Half is the level that means no knowledge.

| Keyword | Verdict | Qualifying records | Agreement, overall and per field |
|---|---|---:|---|
| lifelink | pass | 432 | 98.1% overall; controller life_delta 98% |
| double strike | pass | 244 | 71.7% overall; carrier damage_taken 52%, carrier died 64%, defending player life_delta 76%, opponent damage_taken 69%, opponent died 100% |
| first strike | probe, under-sampled | 47 | carrier damage_taken 66%, carrier died 60% |
| deathtouch | probe, under-sampled | 69 | opponent died 88% |
| trample | probe, under-sampled | 179 | defending player life_delta 83% |
| indestructible | probe, under-sampled | 19 | carrier died 100% |
| wither | probe, under-sampled | 11 | opponent −1/−1 counters 100%, opponent damage_taken 82% |
| infect | probe, under-sampled | 73 | defending player poison 91%, life_delta 93%, opponent −1/−1 counters 97%, opponent damage_taken 53% |

Double strike passes on its second hit and not on its first strike. With double strike, the creature it fights dies more often and the defending player loses more life, and the model predicts both. The first-strike half says the carrier kills its blocker before the blocker strikes back, so the carrier takes less damage and dies less often. The model gets the carrier's damage taken right barely more often than chance and its death only somewhat more often. First strike on its own records shows the same weakness. Killing before being struck back is the damage-step mechanism the model has learned least.

Infect shows a narrower gap of the same kind. Its −1/−1 counter field agrees almost every time, and its damage-taken field sits at chance. The model has learned that infect puts counters on a creature and not that the counters replace the damage. Wither, on its eleven records, moves both fields the rules' way far more often than chance.

The six routings say that the evaluation population holds too few of those combats, not that the model fails them. Most of those keywords agree at high rates on the records they have.

### Deathtouch and indestructible combats are scarce because few creatures carry the keywords and Forge's combat AI avoids the combats deathtouch decides

Two causes keep deathtouch and indestructible short of gate 2's 200 qualifying records. Few creatures in these games carry either keyword, so their combats are rare to begin with. And Forge's combat AI declines the attacks and blocks in which deathtouch would decide the outcome, so the combats gate 2 counts are rarer than the keyword's presence on the board implies. The decision records hold too few indestructible cases to show whether the AI avoids indestructible as well.

Deathtouch and indestructible fall short of 200 qualifying records on a 1,000-game stratum, and so does first strike. The rates are gate 2's qualifying records on the 1,000 game-disjoint games, and the games needed are 200 divided by that rate.

| Keyword | Qualifying records per game | Games for 200 |
|---|---:|---:|
| first strike | 0.047 | ~4,300 |
| deathtouch | 0.069 | ~2,900 |
| indestructible | 0.019 | ~10,500 |

The shortage starts on the board, before qualification. Deathtouch and indestructible creatures fight far less often than creatures without a damage-step keyword. The table counts every time a creature attacked or blocked in a combat record of the 1,000 game-disjoint games.

| Creature | Times it attacked or blocked |
|---|---:|
| no damage-step keyword | 17,437 |
| deathtouch | 403 |
| indestructible | 112 |

The raw corpus holds 120,242 games, so the 10,500 games indestructible needs are available without collecting more. The [gen-2 design](2026-09-18-effect-model-gen2-improvements-design.md) takes that up.

The avoidance cause cannot be read off combat records. A combat record exists only when Forge attacked, so an attack Forge declined leaves no combat record at all. The playability decision points show the declined options instead. An `attackers` record lists the creatures the rules let the active player attack with, and a `blockers` record lists the creatures that may legally block one attacker. `scripts/analyze_keyword_combat_avoidance.py` reads both over the two validation strata, 6,848 games kept whole, and joins each to the same turn's combat record to see what Forge chose.

The script keeps only the records taken at the real decision:

- For attacking, an `attackers` record whose snapshot phase is `combat_declare_attackers` and whose actor is the active player. Each legal attacker is classed by the worst block it faces from the defender's untapped creatures, and counts as attacked if the combat record shows it attacking.
- For blocking, a `blockers` record whose phase is `combat_declare_blockers` and whose anchor attacker is attacking. Each legal (attacker, blocker) pair is classed by what the block would do, and counts as blocked if the combat record shows that block.
- Only two-player games are read. Creatures with first strike or double strike are left out on both sides, because they change who kills whom before damage is compared. On the attacking side, a flyer's possible blockers are approximated as the creatures with flying or reach; the blocking side reads Forge's own legal-blocker lists.

The intervals are 95% Wilson score intervals, which treat each decision as independent. Attackers declared in the same turn are not, so the true intervals are somewhat wider.

An attacker that only a deathtouch creature can kill attacks about as rarely as one facing an ordinary blocker that kills it and survives, and far less often than one facing only blockers it survives. Forge treats a deathtouch blocker as lethal. The first deathtouch row is the one that isolates the keyword. Without deathtouch, those attackers would face only blockers they survive, a class that attacks about half the time. With it, they attack at well under half that rate, and less often than attackers facing an ordinary trade.

| Attacker's worst possible block | Decisions | Attacked | 95% interval |
|---|---:|---:|---|
| no blocker | 2,769 | 88.4% | 87.2–89.5% |
| only blockers it survives | 2,652 | 51.5% | 49.6–53.4% |
| an ordinary blocker trades with it | 2,345 | 35.9% | 34.0–37.9% |
| a deathtouch blocker kills it, and it would survive that blocker without deathtouch | 97 | 19.6% | 12.9–28.6% |
| a deathtouch blocker kills it, and it would die anyway | 48 | 18.8% | 10.2–31.9% |
| an ordinary blocker kills it and survives | 5,028 | 14.1% | 13.2–15.1% |
| an indestructible blocker kills it | 4 | 50.0% | 15.0–85.0% |

A block that would kill the attacker but lose the blocker only because the attacker has deathtouch is made less than half as often as an ordinary trade. The intervals of the two rows do not overlap. The blocks that only deathtouch turns into chump blocks are too few to separate from ordinary chump blocks, and the two indestructible rows hold fourteen pairs between them.

| What the block would do | Pairs | Blocked | 95% interval |
|---|---:|---:|---|
| ordinary, nobody dies | 568 | 31.9% | 28.2–35.8% |
| ordinary, the blocker kills the attacker and survives | 1,258 | 28.2% | 25.8–30.8% |
| ordinary chump block | 3,563 | 25.8% | 24.4–27.3% |
| chump block, only because the attacker has deathtouch | 23 | 26.1% | 12.5–46.5% |
| ordinary trade | 1,755 | 24.6% | 22.7–26.7% |
| trade, only because the attacker has deathtouch | 57 | 10.5% | 4.9–21.1% |
| the blocker dies, and indestructible saves the attacker | 11 | 18.2% | 5.1–47.7% |
| nobody dies, and indestructible saves the attacker | 3 | 33.3% | 6.1–79.2% |

The combats that gate 2 counts for deathtouch are those where the keyword changes who dies. Those are the attacks and blocks Forge declines most often, so on-policy games reach them far more rarely than the keyword's presence on the board would. The random player of the gen-2 design ([`2026-09-18-effect-model-gen2-improvements-design.md`](2026-09-18-effect-model-gen2-improvements-design.md)) declares attacks and blocks without this avoidance.

### Ward sits nearer every longhand twin than the median bare keyword, but deathtouch is nearer still

The ward canary reports a pass. Ward's vector is closer to each of its four functional twins than to the median bare keyword. A functional twin is a real card line that spells out ward's effect without the keyword: an opponent's spell or ability that targets the permanent is countered unless its controller pays, or costs more to cast. Distances are cosine distances, one minus the cosine similarity, so 0 is the same direction and 1 is orthogonal.

| Line compared with `ward {2}` | Card | Cosine distance |
|---|---|---:|
| "…you or a permanent you control becomes the target…, counter that spell or ability unless its controller pays {1}." | Unsettled Mariner | 0.202 |
| "…CARDNAME becomes the target…, counter that spell or ability unless its controller pays {2}." | Frost Titan | 0.366 |
| "…a sliver creature you control becomes the target…, counter that spell or ability unless its controller pays {2}." | Diffusion Sliver | 0.392 |
| "spells your opponents cast that target CARDNAME cost {2} more to cast." | Boreal Elemental | 0.688 |
| nearest bare keyword (deathtouch) | | 0.314 |
| median over 20 bare keywords | | 0.769 |
| farthest bare keyword (flying) | | 1.316 |

Measured against the nearest bare keywords instead of the median, the two twins that restate ward {2} exactly would fail. Deathtouch is closer to ward than Frost Titan's line, which is ward {2} written out in full, and than Diffusion Sliver's line. Double strike and flash are about as close as Diffusion Sliver's line. The cost-increase twin sits nearest the median, so the encoder links ward with the counter-unless-paid trigger far more than with a tax paid up front.

The canary reads the shipping cache, which encodes `ward {2}` and every bare keyword as its reminder text rather than as the keyword token. The ward token itself sits further from Diffusion Sliver's line than the cached vector does, at a cosine distance of 0.549 against 0.392, and within 0.08 of the cached distance from the other three twins.

### The nearest neighbours of a line are the same effect with a different amount, target or cost

Each query's three nearest lines do the same thing as the query. Every neighbour has a cosine similarity of at least 0.99 to its query. Each query is pinned to one card, because the same prose line compiles to different scripts on different cards.

| Query (card) | Three nearest lines, nearest first |
|---|---|
| destroy target creature. (Murder) | destroy target creature or vehicle.; destroy all creatures with no counters on them.; destroy target blocking creature. |
| draw a card. (Think Twice) | {6}{U}: draw a card.; draw a card.; {2}{B}, pay 2 life: draw a card. |
| CARDNAME deals 3 damage to any target. (Lightning Bolt) | CARDNAME deals 4 damage to any target.; CARDNAME deals 5 damage to any target.; CARDNAME deals 2 damage to any target. |
| target creature gets +2/+2 until end of turn. (Artful Maneuver) | the same line with a soulbond clause; target creature gets +1/+3 until end of turn.; target blocking creature gets +3/+1 until end of turn. |

The neighbours differ from their query in the details the linear probes in the section on what the encoder keeps show it dropping. Lightning Bolt's neighbours change only the damage amount. Two of the draw neighbours add activation costs, {6}{U} and {2}{B} with 2 life. The third is the same prose on another card, compiled to a different script. Murder's second neighbour is a sweeper, so a single-target and a mass version of destroy sit together, as the API-type probe's confusions predict.

### A keyword token encodes only loosely like its own definition, and most closely for the common keywords

A bare keyword token and the definition it stands for land near each other only loosely. Given the encoding of a keyword token, its own definition is the nearest of the 203 definitions one time in ten. A random ordering would put it first one time in 203. Expansion dropout, in "New keywords are handled by expansion dropout over their definitions" above, was meant to teach the encoder that the two are the same thing.

The test encodes every keyword line of the corpus twice with the shipping checkpoint. A keyword line's script text is the keyword's display name, with its parameter where it has one: `Flying`, `Ward:2`, `First Strike`. The bare encoding reads the keyword token, as training does three times in four and gates 1 and 2 always do. The expanded encoding reads the definition in the token's place, which is the reminder text Forge prints for the keyword. Expansion fires on 203 of the 255 keyword names in the corpus. For each keyword, the 203 definitions are ranked by the cosine similarity of their encoding to the bare one, where 1 is the same direction and 0 is orthogonal. Mean reciprocal rank (MRR) is the average of one over the rank of the right definition: 1 when it always comes first, 0.029 under a random ordering of 203. The last column ranks the definition among all 37,106 unique script texts of the corpus instead, where a random ordering gives a median near 18,550. The script and its full outputs are `scripts/effect_embedding_probes/keyword_expansion.py` and `output/effects/reports/keyword-expansion-20260919/`.

| Keywords | Count | Median cosine to own definition | Median cosine to other definitions | Own definition first | Own definition in top 5 | MRR | Median rank of own definition among corpus texts |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 203 | 0.76 | 0.60 | 9.9% | 21.7% | 0.16 | 4,130 |
| on 300 or more lines | 14 | 0.74 | 0.27 | 28.6% | 35.7% | 0.36 | 1,054 |
| on 50 to 299 lines | 24 | 0.82 | 0.43 | 20.8% | 45.8% | 0.33 | 906 |
| on 10 to 49 lines | 137 | 0.75 | 0.61 | 8.0% | 19.0% | 0.14 | 4,149 |
| on fewer than 10 lines | 28 | 0.74 | 0.63 | 0.0% | 7.1% | 0.05 | 5,839 |
| alternative cost or activated | 50 | 0.91 | 0.62 | 22.0% | 52.0% | 0.34 | 438 |
| combat damage | 14 | 0.65 | 0.45 | 14.3% | 21.4% | 0.21 | 6,332 |
| cost-modifying | 20 | 0.69 | 0.64 | 5.0% | 5.0% | 0.08 | 7,529 |
| evasion | 10 | 0.69 | 0.61 | 10.0% | 10.0% | 0.14 | 4,325 |
| triggered | 51 | 0.37 | 0.54 | 3.9% | 13.7% | 0.10 | 5,740 |
| other | 58 | 0.76 | 0.60 | 5.2% | 10.3% | 0.09 | 4,614 |
| with a parameter | 103 | 0.87 | 0.64 | 14.6% | 33.0% | 0.23 | 1,820 |
| without a parameter | 100 | 0.63 | 0.51 | 5.0% | 10.0% | 0.09 | 6,130 |
| random ordering | | | | 0.5% | 2.5% | 0.029 | about 18,550 |

Common keywords find their definitions most often, and rare ones almost never. No keyword carried by fewer than ten lines ranks its own definition first. Triggered keywords such as prowess and exalted sit furthest from their definitions. Their token is less similar to its own definition than to the median other keyword's. Cost-modifying keywords such as convoke and kicker rank their own definitions lowest by MRR. Alternative costs and activated keywords such as cycling and equip do best of the kinds on every column.

The keywords with a parameter are flattered by how expansion works. Expansion replaces only the keyword word and leaves the parameter behind, so `Ward:2` and its expansion both end in the tokens `: 2`. Part of their similarity is that shared tail.

Well-known keywords split into two groups. Flying, equip, lifelink, cycling and ward rank their own definition first. Flash, menace, hexproof, prowess and exalted rank it far down, and for hexproof and prowess the cosine is negative.

| Keyword line | Lines carrying it | Cosine to own definition | Rank of own definition among 203 |
|---|---:|---:|---:|
| `Flying` | 3,443 | 0.91 | 1 |
| `Equip:2` | 655 | 1.00 | 1 |
| `Lifelink` | 406 | 0.88 | 1 |
| `Cycling:2` | 306 | 0.95 | 1 |
| `Ward:2` | 216 | 0.80 | 1 |
| `Flash` | 628 | 0.20 | 116 |
| `Menace` | 431 | 0.22 | 51 |
| `Hexproof` | 116 | −0.14 | 84 |
| `Prowess` | 97 | −0.30 | 87 |
| `Exalted` | 35 | 0.27 | 140 |

Real cards that spell out a keyword's effect without naming it sit next to the keyword's definition, not next to its token. These longhand twins were chosen by hand and include the ward canary's. For each twin line, the 203 keywords are ranked by cosine similarity to it twice: once by their token encodings and once by their definitions. Black Bolt's "whenever you cast a noncreature spell, +2/+2" ranks prowess 194th of 203 by the token and first by the definition. The two exalted twins rank exalted between 136th and 160th by the token and second or third by the definition. Lifelink's twins rank the token first and the definition third. Ward's twins are split: the token ranks ward higher for three of them and the definition for two. Canopy Cover's two static lines find neither flying nor hexproof.

| Twin line spells out | Card | Keyword | Rank of the keyword by its token | Rank by its definition |
|---|---|---|---:|---:|
| noncreature spell, +2/+2 | Black Bolt | prowess | 194 | 1 |
| attacks alone, +1/+1 | Strategic Intervention | exalted | 160 | 2 |
| Samurai or Warrior attacks alone, +1/+1 | Eiganjo Exemplar | exalted | 136 | 3 |
| becomes blocked, defender loses 4 life | Vedalken Ghoul | afflict | 37 | 2 |
| blocks or becomes blocked, +1/+1 | Jukai Trainee | bushido | 22 | 2 |
| can attack as though it had haste | Instill Energy | haste | 50 | 1 |
| damage to a creature, destroy it | Lowland Basilisk | deathtouch | 97 | 13 |
| damage to a player, poison counter | Pit Scorpion | toxic | 108 | 71 |
| deals damage, you gain that much life | Doubtless One, Horned Cheetah | lifelink | 1 | 3 |
| you or a permanent you control becomes the target, counter unless pays {1} | Unsettled Mariner | ward | 3 | 2 |
| becomes the target, counter unless pays {2} | Frost Titan | ward | 20 | 33 |
| you become the target, counter unless pays {1} | Amulet of Safekeeping | ward | 6 | 24 |
| a Sliver becomes the target, counter unless pays {2} | Diffusion Sliver | ward | 122 | 89 |
| spells that target it cost {2} more | Boreal Elemental | ward | 148 | 157 |
| can't be blocked except by flying or reach | Canopy Cover | flying | 186 | 181 |
| can't be targeted by opponents | Canopy Cover | hexproof | 201 | 68 |

The encoder has learned a keyword token as a symbol of its own rather than as an abbreviation of its definition. The token and the definition agree best for the keywords the corpus shows most often.

### An unknown keyword expands only when its name is one word, and its definition lands far from the trained keyword's vector

A keyword the vocabulary does not know is meant to be read through its definition, and that works only for keywords whose name is a single word. The vocabulary is the fixed list of 5,000 tokens the encoder has an embedding for, and a token outside it reads as the unknown token `[UNK]`. Expansion looks a definition up by the token the tokenizer produced for the keyword. A multi-word name such as `First Strike` becomes one token, `first_strike`, only when the vocabulary holds that merged entry, and the vocabulary holds it only for a keyword it already knows. An unknown one-word keyword still produces a token spelled like the keyword, so its definition is found and always expanded. Reflect and Transfigure read this way. An unknown multi-word keyword stays separate words, none of which names a definition. A hyphenated keyword never expands, known or not. The tokenizer cuts `Jump-start` at the hyphen, while the definition is looked up under `jump-start`, a token the tokenizer can never produce.

Four keywords in the corpus have a definition and never expand, on 44 lines between them. Of the 202 definitions, five have no vocabulary token: the three multi-word or hyphenated keywords in the table, and Reflect and Transfigure, which expand anyway. Every other multi-word keyword has its merged token.

| Keyword | Lines carrying it | What the encoder reads | Why it does not expand |
|---|---:|---|---|
| Starting intensity | 20 | `starting_intensity : 0` | its definition has no reminder text |
| Jump-start | 13 | `jump - start` | cut at the hyphen |
| Web-slinging | 10 | `web - slinging : 2 w` | cut at the hyphen |
| Beam me up | 1 | `beam me up : 2 u` | no merged token, because the vocabulary does not know the keyword |

Where the definition does expand, a new keyword lands nearer the cards that spell out its effect than the trained keyword does, and far from the trained keyword's vector. The simulation deletes each of the 203 keywords from the vocabulary in turn and encodes its line with the definition forced in, as a new keyword would be encoded. That encoding is compared with the trained keyword's token encoding, the vector the effect predictor learned the keyword from. The `[UNK]` columns encode the same line with no definitions available, so the keyword reads as a bare unknown token.

| Keywords | Count | Median cosine, simulated to trained | Trained keyword first among 203 | In top 5 | MRR | Median rank of trained keyword among corpus texts | `[UNK]`: trained keyword first | `[UNK]`: MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 203 | 0.75 | 9.9% | 20.2% | 0.15 | 5,216 | 3.9% | 0.08 |
| on 300 or more lines | 14 | 0.64 | 28.6% | 35.7% | 0.31 | 3,986 | 0.0% | 0.02 |
| on 50 to 299 lines | 24 | 0.79 | 20.8% | 37.5% | 0.27 | 3,152 | 0.0% | 0.03 |
| on 10 to 49 lines | 137 | 0.74 | 6.6% | 17.5% | 0.13 | 5,036 | 3.6% | 0.08 |
| on fewer than 10 lines | 28 | 0.76 | 7.1% | 10.7% | 0.11 | 5,373 | 10.7% | 0.18 |
| alternative cost or activated | 50 | 0.90 | 14.0% | 28.0% | 0.22 | 1,029 | 2.0% | 0.05 |
| combat damage | 14 | 0.58 | 21.4% | 28.6% | 0.25 | 8,766 | 0.0% | 0.04 |
| cost-modifying | 20 | 0.67 | 0.0% | 15.0% | 0.06 | 4,870 | 5.0% | 0.09 |
| evasion | 10 | 0.69 | 20.0% | 30.0% | 0.24 | 8,885 | 0.0% | 0.01 |
| triggered | 51 | 0.37 | 9.8% | 19.6% | 0.14 | 6,865 | 0.0% | 0.05 |
| other | 58 | 0.73 | 5.2% | 12.1% | 0.10 | 5,801 | 10.3% | 0.16 |
| random ordering | | | 0.5% | 2.5% | 0.029 | about 18,550 | 0.5% | 0.029 |

The simulated keyword finds the trained keyword first about as often as the trained keyword finds its definition in the section above. For the median keyword, thousands of corpus texts sit closer to the simulated keyword than the trained keyword does. A bare `[UNK]` finds the trained keyword less often overall. It does better only for the keywords on fewer than ten lines, the cost-modifying ones and the unclassified ones.

The simulated keyword sits nearer the longhand twins than the trained keyword does, except for lifelink's twins and four of ward's five. The table ranks each twin line among all 37,106 corpus texts by cosine similarity, once from the simulated keyword and once from the trained one.

| Twin line's card | Keyword | Twin's rank from the simulated keyword | Twin's rank from the trained keyword |
|---|---|---:|---:|
| Black Bolt | prowess | 148 | 23,178 |
| Strategic Intervention | exalted | 522 | 29,556 |
| Eiganjo Exemplar | exalted | 57 | 25,642 |
| Vedalken Ghoul | afflict | 260 | 23,134 |
| Jukai Trainee | bushido | 27 | 21,318 |
| Instill Energy | haste | 9 | 487 |
| Lowland Basilisk | deathtouch | 106 | 5,222 |
| Pit Scorpion | toxic | 11,185 | 20,885 |
| Canopy Cover | flying | 17,818 | 19,763 |
| Canopy Cover | hexproof | 2,756 | 35,470 |
| Doubtless One, Horned Cheetah | lifelink | 1,148 | 806 |
| Unsettled Mariner | ward | 119 | 108 |
| Frost Titan | ward | 1,026 | 275 |
| Amulet of Safekeeping | ward | 1,059 | 279 |
| Diffusion Sliver | ward | 1,368 | 2,331 |
| Boreal Elemental | ward | 13,059 | 7,929 |

A new keyword therefore reaches the effect predictor as a vector far from where a trained keyword with the same meaning sits. Whether the predictor reads it correctly is not measured. The zero-shot keyword check needs a checkpoint trained with a keyword withheld, and this one withheld none. Everything in this section is on the script surface, because no prose-surface checkpoint exists to compare with.

### Six checks report nothing, and none of them because of the model

Each of the six is missing an input: a baseline cache, a label file, a withheld keyword, or a record kind the corpus does not collect yet.

| Check | Why it reports nothing |
|---|---|
| no-state geometry comparison | The no-state run never trained its encoder, so its cache would hold the output of random weights. |
| decodability battery | It reads `output/sealed/cards-win-rates.txt`, which is not present locally. |
| zero-shot keyword check | The checkpoint withheld no keyword, so there is nothing to measure. |
| matched real-vs-fork, probe diff, role polarity | They need fork, probe and mana records, which the corpus does not have yet. |

The UMAP projection runs over the same 39,260 unique texts gate 3 measures. It reports only that count and saves no picture, so it adds nothing to read here.

The taxonomy geometry comparison does report. The taxonomy baseline's vectors have a slightly higher mean pairwise cosine than the full model's, 0.173 against 0.152, and half its concentration on the top principal component, 20.1% against 40.0%.

### The full model predicts unseen text better than the identity baseline predicts text it has memorized

The full model has the lowest loss on both validation strata. Its card-disjoint loss is below even the identity baseline's game-disjoint loss. Game-disjoint games draw on texts both models trained on, so that figure is what pure memorization achieves: reading the text does better on unseen abilities than recall does on seen ones. The taxonomy baseline sits between the two on card-disjoint loss. Knowing an ability's API type and which parameters it sets, without their values, recovers part of what the encoder gains over identity.

![Train, card-disjoint and game-disjoint loss per epoch, one panel per model](images/2026-09-19-effect-model-losses-by-stratum.png)

*Source: `scripts/plot_effect_model_training.py`.*

| Model | Best epoch | Train | Card-disjoint | Game-disjoint |
|---|---:|---:|---:|---:|
| full | 39 of 40 | 3.4287 | 2.9146 | 2.6287 |
| identity | 34 of 36 | 3.8045 | 4.0831 | 3.4496 |
| taxonomy | 21 of 26 | 3.9906 | 3.7567 | 3.4415 |
| state-only | 23 of 28 | 4.2424 | 4.3604 | 4.0629 |
| no-state | 23 of 28 | 10.2220 | 9.0418 | 8.9852 |

The ranking does not come from the runs' unequal lengths. At epoch 21 the full model's card-disjoint loss is 3.12, already below every baseline's best.

The state-only baseline sets the floor for a model that reads no text, and reading the text lowers the card-disjoint loss by about a third from that floor. The taxonomy baseline recovers about two fifths of the full model's gain, and the identity baseline about a fifth. Identity holds only untrained vectors for held-out texts, so its gain on this sample comes from the texts it did train on: the other abilities on the board, and the acting abilities of records in these games that are not held out.

Identity and state-only do worse on the card-disjoint sample than on their own training stream. For full and taxonomy, training loss sits above both validation losses. Training loss is measured with the anti-memorization noise on `e` and the dropout of context abilities switched on, averaged over an epoch while the weights change. Validation is measured at the end of the epoch with both off. The validation samples are drawn in the same class mixture as training batches, so the mixture does not explain the ordering. Identity's card-disjoint loss sits above its training loss anyway. The card-disjoint sample holds texts it never trained on, and for those it has only an untrained vector. State-only reads no text, so its smaller excess comes from the sample's boards, which the gap comparison below shows are harder to predict than the game-disjoint sample's.

The validation curves are smooth and the training curve is jagged because validation scores the same fixed 2,048-record sample per stratum every epoch. Those samples are not the gate-one slice, so these losses and gate 1 describe different populations. Every loss jumps between epochs 2 and 3, when the sparse fields join the loss, and values on either side of that line are not comparable. The full model's card-disjoint loss first comes within 5% of its best at epoch 28 and stays there, apart from small rises at epochs 31 and 32.

### The full model loses no more on unseen text than the state-only baseline does

The full model's card-disjoint loss exceeds its game-disjoint loss by the same amount as the state-only baseline's. State-only reads no text, so its gap between the two samples measures only how much harder the card-disjoint games' boards are to predict. A model that lost anything on held-out text would show a larger gap than that. The full model's gap is no larger, and the taxonomy baseline's is larger by only a few hundredths. The identity baseline's gap is about twice as large, and the excess is what it had memorized for the texts it trained on.

| Model | Card-disjoint | Game-disjoint | Gap |
|---|---:|---:|---:|
| full | 2.9146 | 2.6287 | 0.29 |
| taxonomy | 3.7567 | 3.4415 | 0.32 |
| identity | 4.0831 | 3.4496 | 0.63 |
| state-only | 4.3604 | 4.0629 | 0.30 |

The card-disjoint sample mixes records whose acting text is held out with records of the same games whose acting text is not. The comparison is therefore weaker than one on the gate-one slice alone, which holds only held-out acting texts.

### The no-state baseline read no ability text, so it cannot test whether the board improves `e`

The no-state run zeroes the acting ability's vector along with the board state and the board's ability vectors. The design called for keeping the acting ability's vector, so that the baseline reads the text and never the board. With every vector zeroed, no gradient reaches the encoder: its gradient norm reads zero at every one of the 7,168 shards whose last step the log reports it for. The effect predictor learned one average effect per record kind, and the encoder kept its random initial weights.

Its loss is therefore the floor for a model given no input at all, and it tells nothing about the claim the baseline was built to test: that conditioning on the board yields a better `e`. Retraining it with the acting vector restored costs about ten hours of training for a comparison expected to say little, so that claim stays untested.

### Life, damage and the affected gate flatten within ten epochs, keyword and zone predictions improve until about epoch 30, and the blocker fields stop moving after epoch 3

Explained % measures how much of a field's loss the model removes compared with the best constant prediction. It is `1 − loss / floor`, where the floor is the loss of the best constant predictor for that field on the card-disjoint sample, so 0% means predicting the base rate.

![Full model, explained % per field per epoch on the card-disjoint sample](images/2026-09-19-effect-model-per-field.png)

*Source: `scripts/plot_effect_model_training.py`. End labels are epoch-40 values.*

Life change, damage taken and the affected gate are learned first: each is within a few points of its final level by epoch 10. Power and toughness change level off soon after. Keywords gained starts lowest, when the sparse fields switch on at epoch 3, and climbs until about epoch 30. Zone outcome follows the same slow rise. Cards drawn keeps creeping up until the end of the run.

The two blocker fields are the exception. `min_blockers` reaches 76% by epoch 3 and does not move after, and `blocker_legal` stays near 63% throughout. Both are combat and playability fields decided by the board rather than by the ability text, and the model finds what the board tells it within the first few epochs.

### Reading the text helps most on the fields whose value the text states

The full model's advantage over identity is largest for keywords gained, zone outcome, and power and toughness change. Those are the fields whose value an ability's text writes down: which keyword it grants, how much it pumps, where it sends a creature. It is smallest for damage taken, and zero for the two blocker fields, which the board decides.

![Full model and identity baseline, explained % per field at each run's best epoch](images/2026-09-19-effect-model-per-field-paired.png)

*Source: `scripts/plot_effect_model_training.py`. Full at epoch 39, identity at epoch 34, both on the card-disjoint sample.*

| Field | Full | Identity | Gap (points) |
|---|---:|---:|---:|
| keywords_gained | 92% | 56% | +36 |
| zone_outcome | 91% | 76% | +15 |
| toughness_delta | 82% | 69% | +13 |
| power_delta | 80% | 68% | +12 |
| gate | 79% | 74% | +5 |
| life_delta | 86% | 81% | +5 |
| cards_drawn | 72% | 67% | +5 |
| damage_taken | 75% | 74% | +1 |
| blocker_legal | 63% | 63% | 0 |
| min_blockers | 76% | 76% | 0 |

Keywords gained is where memorization fails worst. The card-disjoint sample contains texts the identity baseline never trained on, and for those it has no way to know which keyword a "gains …" ability grants. The encoder reads the keyword off the script.

### The board alone decides damage, life and blocking, and the text decides keywords, counters, tapping and library events

The state-only baseline shows how much of each field the board predicts with no text at all. Against it, the text adds almost nothing to damage taken, life change, whether an entity is affected, and the two blocker fields. It adds the most to the fields whose value an ability's text states: which keyword it grants, how many +1/+1 counters it places, whether it taps or untaps, and what it does to a library. The table below adds the taxonomy and state-only baselines and the fields the previous table left out, all at each run's best epoch on the card-disjoint sample.

| Field | Full | Taxonomy | Identity | State-only | Full − state-only (points) |
|---|---:|---:|---:|---:|---:|
| keywords_gained | 92% | 45% | 56% | 36% | +56 |
| library_events | 90% | 63% | 58% | 51% | +39 |
| counters_delta_p1p1 | 83% | 73% | 46% | 46% | +37 |
| tap_state | 93% | 59% | 55% | 58% | +35 |
| toughness_delta | 82% | 77% | 69% | 59% | +23 |
| poison_delta | 64% | 53% | 69% | 42% | +22 |
| power_delta | 80% | 75% | 68% | 59% | +21 |
| zone_outcome | 91% | 80% | 76% | 73% | +18 |
| cards_discarded | 74% | 57% | 62% | 67% | +7 |
| gate | 79% | 75% | 74% | 73% | +6 |
| cards_milled | 61% | 61% | 47% | 56% | +5 |
| cards_drawn | 72% | 66% | 67% | 67% | +5 |
| life_delta | 86% | 83% | 81% | 82% | +4 |
| damage_taken | 75% | 75% | 74% | 74% | +1 |
| blocker_legal | 63% | 64% | 63% | 63% | 0 |
| min_blockers | 76% | 76% | 76% | 76% | 0 |

The taxonomy baseline recovers most of the text's gain on +1/+1 counters, power and toughness, and little of it on keywords gained. Its hash records which parameters a script sets and none of their values. That is enough to know an ability pumps or places counters, and not enough to know which keyword it grants, because the keyword is a parameter value.

The identity baseline does worse than state-only on cards milled, cards discarded and tapped state. For a held-out text it feeds the effect predictor an untrained vector, an input unlike anything the predictor saw in training, and the predictor predicts worse from it than from the zero vector state-only gives it. Gate 1 measures the full model against identity, so its margins slightly overstate what reading the text adds over predicting from the board alone.

