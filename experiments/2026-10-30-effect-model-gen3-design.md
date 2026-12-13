# Ability effect model — gen-3 (draft)

## TL;DR

Gen-2's model can reach a good loss without learning many rules of the game: its corpus is balanced
by card text and rule family rather than by rule, its collectors lost or mislabelled some events,
and its input and outputs leave out what decides many rules. Gen-3 collects a new corpus balanced
rule by rule, reads every line of a permanent tied to its card, and judges checkpoints by probes and
by rule scenarios drawn from a catalogue of the Comprehensive Rules. Its model as built can learn
1,275 of the catalogue's 1,647 mechanical and legality rules. Gen-3's first training run reaches a
control score of 0.64. It predicts timing, cost and target legality almost perfectly and combat
well, but not evasion, blocking legality, coloured mana or first strike. It reads a real card's
line as English and an altered card's line as script, and the two readings of one line land near
each other but not together, so the altered cards' contrasts reach real cards only in broad terms.
Gate 1, a baseline and the relation tables' effect are not yet measured.

## Background

Gen-3 is the third generation of the ability effect model. Gen-2 is described in
[`2026-09-18-effect-model-gen2-improvements-design.md`](2026-09-18-effect-model-gen2-improvements-design.md),
called the gen-2 record below. Gen-3 collects its corpus from scratch and keeps no gen-1 or gen-2
record. Its record schema is therefore a new version: a field can change meaning or go away, and no
gen-3 reader needs to read a gen-2 shard.

A few terms recur. A record is one observed game event: an ability resolving, a combat, a trigger, a
legality decision. A resolution record comes in two halves joined by a link, the cost half and the
effect half. A record names the ability that acted by its provenance key, the script file, face,
trait kind and index of the Forge trait. A sidecar is the file beside each converted card that maps
those keys to the card's rendered ability lines. An output field is one quantity the effect predictor
predicts for a card or a player, such as damage taken or life change, and the gate is the head's
predicted chance that a card is affected at all. The random player is a player that makes a random
legal choice at a share of its decisions instead of the Forge AI's. A probe fork is a copy of the
game, taken at the combat damage step, in which one keyword is stripped from one creature to see
what changes.

The subsections below give gen-2's gaps, the most important first. Gen-2 counts coverage by card
text, not by the rules of the game, and its model cannot learn many rules even where a record shows
them. Training, early stopping and the loss each have a gap of their own. The rules that depend on
whose turn it is, and several combat and keyword rules, are recorded or read wrongly. The last
subsections hold the collector and build defects, which gen-3 fixes before its first game.

### Gen-2 balances its corpus by card text and rule family, so whether a rule of the game is covered is never counted

**Coverage is measured by text and by rule family, not by the rules of the game.** A rule family is
the script-level class `build-corpus` balances on, such as an ability's API type or a trigger's
mode. Whether the corpus shows the legend rule, a creature dying at toughness 0, or two continuous
effects applied in layer order is never counted. Coverage rounds target cards, and a rare
interaction between rules may never occur in a sealed game at all.

**Only about half of the Comprehensive Rules have an outcome a record could show, and how many of
those the corpus shows is never counted.** Deck construction, mulligans, multiplayer variants and
most priority bookkeeping have no counterpart in an effect record. A catalogue of the rules, built
for gen-3 in `rules/`, sorts every rule by whether a record can show it. It took the 2026-09-25
edition of the Comprehensive Rules, from magic.wizards.com, split it into units, triaged every rule,
and wrote a scenario for every rule with an outcome
([Description](#gen-3-indexes-its-corpus-by-the-rules-of-the-game)). `rules/README.md` gives its
formats, `rules/STATUS.md` the per-unit checklist, and `rules/FINDINGS.md` the detail behind this
section.

#### Triage finds half of the rules have an observable outcome, and one in eight of those needs a new record field

**Triage asked of every rule whether the engine decides an observable outcome once the decisions are
made.** Each rule got one of five categories:

- **mechanical:** the engine decides an outcome, such as a zone change, damage, a resolution or
  fizzle, or a trigger firing. Legality rechecked at resolution, as in 608.2b, counts here.
- **legality:** the engine decides whether an action is allowed when it is taken, such as casting
  timing, legal targets or legal blocks.
- **decision:** a choice a player makes, such as ordering triggers or assigning combat damage.
- **definitional:** a term or characteristic with no outcome of its own.
- **out of scope:** cannot occur in a Forge two-player game, or is not game mechanics.

A mechanical or legality rule also got its observability, the gen-2 record kinds that could show it,
and its outcome in one sentence.

**Mechanical and legality rules are about half the document.** Chapter 7, the keyword sections,
holds more than half of the mechanical rules.

| category | rules |
|---|---:|
| mechanical | 1,422 |
| legality | 226 |
| definitional | 775 |
| out of scope | 608 |
| decision | 135 |

Out of scope covers the 302 rules of chapters 8 and 9 and 306 others: game start and mulligans,
deck construction, stickers, the casual-variant card types of chapter 3, ante, and physical card
handling.

**Most mechanical and legality rules are visible in gen-2's record fields, and one in eight needs a
new field.** A direct rule shows in a field such as a resolution's outcome or a playability verdict.
An indirect rule needs a detector over a record's events, such as a state-based death after a
resolution. A rule that needs new fields has an outcome a game shows but no record captures.

| observability, mechanical and legality rules | rules |
|---|---:|
| direct | 708 |
| indirect | 729 |
| needs new fields | 210 |
| none | 1 |

**The rules that need new fields fall into a few families, and game-level designations are the
largest.** Those designations are day and night, the monarch, the initiative, dungeon progress, speed
and the city's blessing. The other families are designations on a permanent, such as renowned, a
soulbond pair or a Room's unlocked halves; characteristics the snapshot does not carry, such as the
X chosen and an Adventure's face on the stack; which layer applied which effect; what a linked
ability remembers; and what happened earlier in the turn. `rules/FINDINGS.md` maps each family to
its rules.

#### The rules split into 410 units, one per section or per keyword

**The edition holds 3,166 numbered rules.** The split writes one line per rule, with its text,
examples and cross-references, and one readable file per unit. A unit is one three-digit section,
such as 704, state-based actions. Sections 701 and 702, keyword actions and keyword abilities, hold
a third of all rules, so there each keyword is its own unit: 702.2 is deathtouch. Chapters 8 and 9,
the multiplayer rules and the casual variants, are out of scope without further reading, because
collection plays two-player games.

### A record that shows a rule does not make the model learn it

**Some outcomes are recorded and never predicted.** A spell's resolution outcome (resolved,
fizzled, partially fizzled) is written on the record's cost half. The model receives it as an
input on the acting ability's slot, and a fizzled spell writes no effect half at all. The model is
therefore told that Red Elemental Blast fizzled and never asked to predict it. Several event types
reach no output either: damage prevented, a regeneration, a player losing the game, an extra turn,
day becoming night. Each still marks the entity as affected, so the model learns that something
happened to it, not what.

**Some deciding facts are recorded and never read.** The input leaves out subtypes, so "Goblins
you control get +1/+1" cannot tell a Goblin from an Elf except through the ability text. It reads
that a permanent is attached to something but not to what, and that a creature blocks but not
which attacker.

**State that gen-2 does not record needs an input slot and an output as well as a record field.**
The monarch, day and night or a dungeon's room appear in no record. Recording them would let a
detector count the rules that use them. The model would also need a slot to read each one, and an
output to predict when it changes.

### Gen-2's model can learn under a third of the rules, and reading every line of a permanent is the change that adds the most

**Gen-2's model can learn fewer than a third of the mechanical and legality rules.** A rule is
learnable when an output is trained on its outcome and the model reads every fact that decides it.
Gen-3 counts this with a map of every rule to the model's inputs and outputs. The map checks each
rule against gen-2's input layout and output heads, as gen-2's code built them, and gives it one of
four output verdicts:

- **trained:** an existing output is trained on the outcome, as gen-2 collects and curates records.
- **recorded:** a record carries the outcome, but no output is trained on it.
- **missing:** no record carries the outcome.
- **planned:** the turn-rule plan already adds the output, as a timing or failed-check column of the
  legality verdict.

`rules/MODEL-FIELDS.md` lists what the model reads and predicts, and `rules/heads/` holds one line
per rule.

#### Three quarters of the rules reach an existing output, and under a third are learnable today

**Most rules that reach an output still depend on a fact the model does not read.**

| output | inputs complete | inputs incomplete | all |
|---|---:|---:|---:|
| trained | 505 | 753 | 1,258 |
| recorded | 58 | 144 | 202 |
| missing | 26 | 101 | 127 |
| planned | 33 | 27 | 60 |
| all | 622 | 1,025 | 1,647 |

**The zone outcome, the trigger bit and the castability verdict carry the most rules.** The zone
outcome says whether a permanent died, was exiled or returned to hand. The trigger bit says whether
a triggered ability fired. The castability verdict says whether a spell or ability could be played.

| existing output, on trained rules | rules |
|---|---:|
| zone outcome | 378 |
| trigger fired | 319 |
| can play | 245 |
| life change | 146 |
| damage taken | 120 |
| affordable | 116 |
| +1/+1 counters | 89 |
| power change | 88 |
| toughness change | 78 |
| gate | 77 |

#### Reading every line of a permanent is the input that matters most, and gen-3 already plans it

**More than a quarter of the rules turn on a line the model does not read.** A rule that depends on a
static, triggered or replacement ability of a permanent other than the acting one cannot be learned:
an anthem on another creature, an enchantment that says creatures can't block, a cost reducer. For
187 rules those lines are the only gap.

**The map counts a line as read whichever card it sits on.** Gen-2's input does not say which card
that is ([Background](#the-model-cannot-tell-which-card-an-ability-line-sits-on-nor-what-a-link-between-two-cards-points-to)),
so for a rule that turns on which permanent carries a line, the count of rules learnable today is
an upper bound. The counts with every planned change assume the `line of` relation.

| fact the model does not read | rules needing it | rules for which it is the only gap |
|---|---:|---:|
| every line of a permanent (planned) | 432 | 187 |
| values chosen earlier: a named colour or creature type, X paid, an optional cost paid | 175 | 75 |
| designations and game-level state: day and night, monarch, dungeon room, Class level | 139 | 47 |
| what happened earlier in the turn or the game | 97 | 35 |
| subtypes | 90 | 17 |
| which face is up, and what a card is a copy of | 88 | 35 |
| the objects exiled with a card, and the contents of hidden zones | 68 | 29 |
| card name, mana cost, token script | 59 | 17 |
| pending shields and delayed triggers: a regeneration shield, "the next time" effects | 57 | 36 |
| what a permanent is attached to, what an attacker attacks, what a stack object targets | 54 | 18 |
| timestamps and order | 28 | 6 |
| owner, active player, priority holder (planned) | 24 | 4 |

**241 rules miss a fact the snapshot already records, which needs only a change to the input
layout.** Subtypes, which face is up, what a card is a copy of, its name, what it is attached to,
what an attacker attacks and what a stack object targets are all in the snapshot and left out of
the model's input. "Goblins you control get +1/+1" is the plainest case: the snapshot knows which
creatures are Goblins, and the model does not.

**Values chosen earlier are the largest gap that needs new collection.** The snapshot records the
choices of the acting ability only: its targets, modes and X. It does not keep a choice made earlier
for a permanent on the board, such as the colour Gods Willing named or the creature type Cavern of
Souls named.

#### 389 rules reach no existing output, and timing and game-level state are the largest families

**A fizzle is the plainest case of a recorded outcome no output is trained on.** The record says
that Red Elemental Blast fizzled, the model reads that as an input, and no output predicts it. The
same holds for a player losing the game, a permanent being copied, or day becoming night.

| outcome with no existing output | rules | rules for which it is the only gap |
|---|---:|---:|
| timing and failed checks of a legality verdict (planned) | 76 | 39 |
| designations and game-level state changing | 76 | 8 |
| zone destinations the zone outcome merges | 51 | 4 |
| copies of spells and permanents | 40 | 4 |
| subtypes, abilities and text gained or lost | 38 | 8 |
| a face turning up, transforming or flipping | 33 | 10 |
| costs after reductions and increases | 30 | 3 |
| phasing in, regeneration, prevention, a replacement's result | 28 | 1 |
| permanent spell resolutions | 27 | 1 |
| a player winning or losing | 26 | 20 |
| targets changed, delayed triggers created, libraries shuffled | 26 | 3 |
| removed from combat, became blocked | 20 | 7 |
| a spell fizzling or partly fizzling | 18 | 10 |
| extra and skipped turns and phases | 16 | 6 |
| legal targets and attack targets | 16 | 4 |
| turn-based actions | 15 | 1 |
| subgames and restarts | 15 | 1 |

**Three of these families are gaps in what gen-2 collects and trains on, not in its heads.**

- **A permanent spell's resolution never reaches training.** A creature or other permanent spell
  resolves through Forge's implicit cast ability, which has no line of text. `build-corpus` refuses
  every resolution record whose acting ability maps to no line. The record of a permanent entering
  the battlefield is therefore dropped, and with it the legend rule after a second Isamaru, Hound of
  Konda resolves.
- **Turn-based actions are dropped.** The draw in the draw step, the cleanup discard, untapping and
  a Saga's lore counter happen while no record is open, and the collector discards events that
  arrive then.
- **The zone outcome merges destinations.** Any move to a library reads as the top of the library,
  and entering the battlefield from any zone reads as a blink. A card shuffled into its library, put
  on the bottom, or returned from the graveyard to the battlefield is labelled as something else.

#### The map reads gen-2's training targets as they were before three later changes

**The map's verdicts predate three changes to gen-2's training targets.** Each output
field is now supervised where the gate fires and the field is present, a trigger record trains only
whether it fired, and `target_legal` sees only positives. A rule the map counts as trained through
the triggering event's targets, or through `target_legal`, may no longer be. The 58 rules trained
on `target_legal` are the largest group affected. `rules/MODEL-FIELDS.md` describes the earlier
targets too.

**Neighbouring rules can read one mechanism differently.** The map was judged rule by rule, so two
rules about one mechanism can get different verdicts. A rule's line carries a note where the
judgement was close.

### The model never reads a permanent's statics, triggers or replacements

**`SnapshotBuilder.printedKeys` fills a permanent's card-slot lines from Forge's
`getSpellAbilities()`, which holds the cast spell and the activated abilities.** Attachment-granted
lines come from the same call on each attachment. About a quarter of the permanents on the
battlefield carry a line this leaves out, and the knowledge-probes record gives the counts. A
keyword's own statics and triggers are left out with them
([keywords](#keywords-reach-the-model-only-as-flags-so-it-infers-what-each-one-does-from-outcomes-alone)).

**What a static has already done reaches the model, and what it decides at the moment of the
record does not.** An anthem's +1/+1 is in the toughness and a granted keyword is in the flags. A
"can't block" static, a replacement that exiles instead of destroying, a damage doubler, or a lord
whose removal shrinks its creatures are text the model needs and never sees. Pacifism shows it an
enchantment attached to a creature and nothing more.

### The model cannot tell which card an ability line sits on, nor what a link between two cards points to

**An ability slot carries no trace of its card.** The trunk reads the board as one sequence: a
`[CARD]` slot for each entity, followed by an ability slot for each of its lines. An ability slot is
the sum of its `e`, an embedding of its slot kind, a position embedding and the charm-mode flag.
Position ids restart at 0 at each `[CARD]`, so the first line of every card has position 1.
Attention knows no order beyond those ids. The trunk therefore reads the lines on the board as one
unordered set, and cannot tell whether lifelink sits on the 2/2 or on the 5/5. The slot's entity id
is kept to key the targets and never reaches the trunk. The specification asks for the reset and
nothing else, and the code does what it asks.

**The gen-2 probes found the board's lines unused, and this explains it.** Replacing the `e` in the card blocks' ability
slots with noise costs nothing measurable on any gen-1 or gen-2 checkpoint ([probes
record](2026-09-19-effect-knowledge-probes-design.md#the-trunk-relies-on-the-acting-abilitys-e-and-replacing-the-e-of-the-abilities-on-the-board-costs-nothing-as-expected)).
A model that cannot place a line on its card has little use for the line. Gen-3's plan to list every
line of a permanent rests on fixing this.

**Several links are recorded with one end only.** A card slot says that the card is attached,
blocking or blocked, and a stack object says how many targets it has, but neither says which slot
is at the other end. Only the links to the acting ability have both ends, as a target bit and a
source bit on each card, because a record has one `[ACT]` slot. With two Auras and two creatures on
the board, the model cannot tell which Aura enchants which creature.

**Which permanents a static affects is a training label and never an input.** A `continuous` record
lists every permanent its static changes and how, and the model is trained to predict that list. On
every other record a creature's boosts are one sum, and nothing says which static supplies them. To
predict that destroying an anthem kills a damaged token, the model has to combine the anthem's
text, the token's boost and what the `continuous` records taught it about that anthem.

### Keywords reach the model only as flags, so it infers what each one does from outcomes alone

**Gen-2's snapshot gives a keyword to the model only as a flag.** The keyword factory attaches a
keyword's script to the card as a static or a trigger, and the snapshot lists neither, so no
keyword's text reaches a card slot. The model has to infer what each flag means from the outcomes it
sees.

**The knowledge probes' evasion grid shows what that costs.** A horsemanship blocker raises the
predicted chance of a block against every evasive attacker: against a flying attacker more than a
flying blocker does, and against a fear attacker more than the artifact and black blockers the rule
allows. A reach blocker barely moves the prediction against a flyer, though the rule treats reach
exactly like flying there. Flying's ranking of allowed over forbidden blocks sits near chance ([the
evasion
grid](2026-09-19-effect-knowledge-probes-design.md#evasion-the-model-knows-an-evasive-attacker-is-hard-to-block-and-which-blocker-answers-it-only-for-horsemanship-and-fear)).

**Forge already writes most of what a keyword does as a script fragment.** The keyword factory turns
75 of Forge's 202 keywords into statics and triggers. `extract-keyword-definitions` records each
fragment as `generated_script`, and flying's fragment names its own answer:

```
Flying        Mode$ CantBlockBy | ValidAttacker$ Creature.Self | ValidBlocker$ Creature.withoutFlying+withoutReach
Horsemanship  Mode$ CantBlockBy | ValidAttacker$ Creature.Self | ValidBlocker$ Creature.withoutHorsemanship
Hexproof      Mode$ CantTarget  | Activator$ Opponent | ValidTarget$ Card.Self
```

Shroud, ward, protection, flanking, prowess, exalted, vigilance, defender and cascade have a
fragment too. Reach, shadow, first strike, deathtouch, trample, lifelink, menace and indestructible
have none: the engine implements them in code. The capture records each keyword's template without
an instance's value, and several keywords that take a value, such as annihilator and bushido, show
no fragment there, so the count of 75 is a floor.

### Some output fields stay weak while the others improve

**A few fields with a real amount to learn barely moved between the first two epochs that scored
them.** The model predicts 46 output fields per entity. Each is scored by its explained deviance:
the share of the loss of the best constant prediction that the model removes, where 0% is no better
than always guessing the field's average. The table reads the first gen-2 arm.

| field | loss of the constant prediction | epoch 3 | epoch 4 |
|---|---:|---:|---:|
| `keywords_gained` | 0.565 | 21% | 21% |
| `poison_delta` | 0.138 | −11% | −14% |
| `life_delta`, for comparison | 2.402 | 80% | 81% |

**Training cannot respond to a weak field.** Gen-2 fixes each record's share of training when the
corpus is built, and the trainer only shuffles within the one shard it holds.

### A rare wording of a common effect gets few examples, and field weighting cannot see it

**Gen-2's arms doubt that an activated ping's target is affected, because training holds few such
pings.** Prodigal Sorcerer's "{T}: deal 1 damage to any target" and its relatives resolve about 70
times in gen-2's whole training corpus, about 45 of them at a creature. "Any target" damage spells
resolve about seven times as often. On arm `e64-lethality`, run B64's last epoch and arm
`e256-lethality`, the gate at the pinged creature sits near an even chance. Reading the same
records with "target creature" in place of "any target" lifts it above nine in ten. The model
therefore knows the effect and has not tied this wording to its target. The last epochs of runs
B128 and B256 learn it, so whether a checkpoint does is the luck of its fit ([the gen-2
record](2026-09-18-effect-model-gen2-improvements-design.md#where-the-model-doubts-that-a-hit-creature-is-affected-the-text-leaves-the-victim-open-or-is-rare-in-training)).

**The field's loss averages the weak spot away.** The gate removes about three quarters of its
constant prediction's loss over the whole corpus and stays level after epoch 20, so a controller
watching each field's loss would have no reason to raise it. The weak spot is one wording in one
situation, an activated "any target" ability whose target is a creature.

**Gen-2's lethality copies do not show the gate new boards.** They already copy most qualifying
pings, but each copy keeps its record's board and target, so the gate sees the same 45 boards over
and over.

### The validation loss is too noisy to stop on, and it disagrees with the probes about which epoch is best

**The card-disjoint loss moves between epochs by about as much as it improves.** Gen-2 training
keeps the epoch with the lowest card-disjoint validation loss and stops after five epochs without a
new lowest, a rule called patience. Late in gen-2's run with 64-dimensional ability embeddings, the
loss went up and down by about 0.1 from one epoch to the next while its trend fell by less than
that per epoch.

| epoch | card-disjoint loss |
|---:|---:|
| 20 | 3.9391 |
| 21 | 4.0106 |
| 22 | 3.9189 |
| 23 | 4.0816 |
| 24 | 3.7801 |
| 25 | 3.7344 |

**An unusually low epoch ends training early and is the checkpoint kept.** It resets the patience
counter and sets a mark that ordinary epochs then fail to beat. Five ordinary epochs in a row then
end training while the trend is still falling. The kept checkpoint is also the luckiest epoch, so
its loss overstates the model.

**After the card-disjoint loss reaches its lowest, the probes keep improving.** Each of gen-2's
four continuation runs kept its best epoch by card-disjoint loss and also probed its last epoch.
The model-level probes ask the model's own outputs targeted questions, such as whether a card is
affected, whether it dies, or whether a target is legal. They are scored mostly as AUC, the chance
that a true case ranks above a false one. In every run the last epoch has the higher card-disjoint
loss, by how the best epoch is chosen. On the same card-disjoint records, the probes rate the last
epoch as good or better in three runs of four, and on the game-disjoint records in all four. The
game-disjoint loss points the same way as the probes in the two 128-wide runs only.

| gen-2 run, best epoch → last epoch | card-disjoint loss | game-disjoint loss | probe mean, card-disjoint records | probe mean, game-disjoint records | "affected" probe, card-disjoint records |
|---|---|---|---|---|---|
| run A64 | 3.519 → 3.759 | 2.906 → 2.913 | 0.953 → 0.951 | 0.958 → 0.960 | 0.979 → 0.981 |
| run B64 | 3.506 → 3.643 | 2.880 → 2.942 | 0.956 → 0.956 | 0.963 → 0.963 | 0.978 → 0.980 |
| run A128 | 3.708 → 3.802 | 2.908 → 2.864 | 0.944 → 0.949 | 0.944 → 0.957 | 0.980 → 0.976 |
| run B128 | 3.634 → 3.689 | 2.860 → 2.846 | 0.945 → 0.948 | 0.952 → 0.955 | 0.981 → 0.982 |

**The loss rises because the model grows more confident, not because it ranks worse.** The rise
sits mostly in the gate and in poison, with power and toughness changes next. In three runs of
four, the probe asking whether a card is affected scores higher on the same records. Log-loss
charges heavily for a confident miss, and a text the model never saw produces a few of those. The
summed loss therefore mixes how well the model ranks outcomes with how well its confidence matches
its accuracy, and the second can move it the wrong way.

### A few large fields carry most of the loss, and a Poisson likelihood fits amounts badly

**The loss is a sum over the 46 output fields, and the gate, damage taken and life carry most of
it.** A field such as `keywords_gained` can get worse without moving the total.

**Life, damage and card counts are scored by a Poisson likelihood, which assumes the variance
equals the mean.** Life and damage swings vary more than that, so a rare large swing is penalized
as if it were nearly impossible.

### The model has to learn every rule that depends on whose turn or which step it is, and gen-2 records several of them wrongly

**The `can_play` label leaves out the casting-timing rule, so the corpus labels a sorcery playable
on the opponent's turn.** A `decision` record's three verdict bits are `can_play`, `affordable` and
`has_legal_target`, and `can_play` is Forge's `SpellAbility.canPlay()`. That call covers split
second and a script's own restrictions: the phases it names, whose turn it requires, activation
limits and zones. The default timing rule lives in a separate call, `canCastTiming`, which no hook
records. Under that rule a spell is cast at sorcery speed unless it is an instant or has flash, and
an activated ability with `SorcerySpeed$` or a loyalty cost needs sorcery timing too. The hook in
`AiController.canPlayAndPayForFace` fires after the AI's own timing check whatever that check
answered, so a sorcery the AI weighs during the opponent's turn is written as playable.

**The AI writes only candidates that already passed `canPlay`.** `AiController.canPlayAndPayFor`
returns before the hook for a candidate that fails it, so every `can_play = false` in the corpus
comes from the random player.

**On a Forge AI player, gen-1 and gen-2 `has_legal_target` and `affordable` record the AI's choices
rather than the rules.** `has_legal_target` reads whether the AI had set targets on the candidate.
The AI sets targets only when its evaluation gets that far and finds a target it wants, so a
candidate the AI put off is written with no legal target. `affordable` comes from
`ComputerUtilCost.canPayCost`, which applies the AI's cost preferences on top of the rules. It
refuses a planeswalker's last loyalty and a Ward cost the AI dislikes, and it draws from the shared
random stream to decide. The random player uses the same cost check, and walks a charm's leftover
chain of chosen modes instead of the modes the charm offers. Verdict-head results and probes on
gen-1 and gen-2 records inherit all of these errors.

**Split second on the stack reaches the model only as the stack card's ability text.** The card
slots' keyword flags have no `split_second`, and the knowledge probes found the trunk reads little
of other cards' text.

**Casting speed is one case of a wider family.** Many texts depend on whose turn or which step it
is:

- **activation restrictions**: "activate only during your turn", "only during combat", "only once
  each turn", "only if you control an artifact";
- **resolution branches**: a spell or ability that does more, or something else, when it resolves
  on its controller's turn or an opponent's;
- **conditional statics**: a permanent whose static abilities differ between its controller's turn
  and an opponent's, so that its keywords or its restrictions change when the turn passes.

A single `can_play` bit or a resolution's outcome often does not say which condition decided it.

**The input states whose turn it is and who holds priority only relative to the acting player.**
The active player is the player whose turn it is (rule 102.1), and changes only when the turn does.
The player with priority is the one allowed to act now (rule 117), which passes back and forth
within a step. The acting player is the record's own notion: the controller of the ability being
recorded, or the player making the decision. Gen-2's global slot says whether the acting player is
the active player and whether they hold priority, a player slot says whether it is the acting
player, and a card slot says whether the acting player controls it. To learn that an opponent's
creature belongs to the active player, the model has to combine two of those flags. The snapshot
records no owner at all, which matters wherever control has changed: a stolen creature, "return it
to its owner's hand", a card going to its owner's graveyard.

**Each condition is seen mostly one way.** Forge's AI casts sorcery-speed spells on its own turn and
holds most instants for the opponent's. Training on that teaches the base rate rather than the
condition, as Forge's lethal removal did for deaths in gen-2.

### Combat records and keyword flags leave out what decides several fights

**A combat record's snapshot already shows the damage of the first creature or player hit.**
`BusBracketCollector.openCombatBracket` takes the snapshot when the step's first damage event
arrives, from `onCardDamaged` or `onPlayerDamaged`. By then Forge has marked that first damage, so
the creature it hit shows it as marked damage, and a player hit first shows the lower life total.
In 26 of the 40 one-on-one blocks gen-2's combat grid reads from the validation strata, the
blocker's marked damage equals the attacker's power. Gen-2's input gives each card a thermometer of
toughness minus marked damage, so the model can read part of the answer off the board.

**A card slot says that a creature is blocking, not which attacker it blocks.** The snapshot records
the pairing in each creature's combat status, `blocking` and `blocked_by`, but the card features
keep only a blocking bit and a count of blockers. With two blocked attackers on the board, the model
cannot tell which blocker deals damage to which attacker. Gen-2's combat grid reads only combats
with one blocked attacker for this reason. The gap reaches abilities too: Skewer Slinger deals 1
damage to the creature it blocks or is blocked by, and run B256's last epoch gives the damaged
creature a gate of 0.13 and 0.02 on gen-2's two probe records for it ([the gen-2
record](2026-09-18-effect-model-gen2-improvements-design.md#where-the-model-doubts-that-a-hit-creature-is-affected-the-text-leaves-the-victim-open-or-is-rare-in-training)).

**Gen-2's keyword flags collapse every protection into one flag.** The overlay maps
`protection_from_red`, `protection_from_blue` and every other protection onto a single `protection`
slot. Protection's text never reaches a card slot, printed or granted, because its fragment is a
static the snapshot leaves out. Gods Willing's "gains protection from the color of your choice"
therefore reaches the model only as the flag, and the flag cannot say which colour. Gen-2's evasion
grid shows the cost: its two protection rows, protection from the blocker's colour and from another
colour, give the model identical inputs and so identical predictions, where the rule forbids the
first block and allows the second.

**Protection is not always from a colour.** Forge's card scripts print protection on 196 cards.
Colours are most of it, and the rest is a long tail, several of its qualities on a single card.
Self-play shows the rare ones in a handful of games at best.

| protection from | printed protection lines |
|---|---:|
| a colour | 153 |
| a creature type, such as Goblins, Dragons or Vampires | 23 |
| a card type, such as artifacts, creatures or instants | 21 |
| multicolored, monocolored, or each colour | 9 |
| a condition, such as mana value 3 or less or a counter | 4 |
| a creature subset, such as legendary creatures or Gods | 3 |
| everything | 1 |

**Combat has no lethality copies, and its boundary stays soft.** A gen-2 lethality copy redraws a
qualifying damage spell's amount and the hit creature's toughness, and labels the death by the rule
rather than by what Forge did. Before the copies, the model separated a lethal block from a
non-lethal one better than a lethal spell from a non-lethal one. With the copies and a tenth of the
learning rate, the spell grid's error falls below every combat grid's. The combat boundary stays
soft on every checkpoint, the attacker's death sits further from the rule than the blocker's, and a
first striker is predicted to die as often as a creature without the keyword.

### Collection can lose or misplace events without leaving a trace

**Events dropped by the collectors are never counted.** An engine event that arrives while no
record is open is discarded, and nothing records that it happened. A state-based death was lost
this way for a whole gen-1 corpus before anyone noticed.

**A death in a later pass of a state-based check can be written into a trigger's record instead of
the resolution's.** Gen-2 holds a resolution's effect half open until the next action begins, so
that the deaths of the state-based check after it join the half. A trigger reaching the stack counts
as such an action. Forge's check runs in passes, and it puts each dies-trigger on the stack at the
end of the pass whose death set it off. That trigger closes the resolution's effect half, and a
death in the next pass lands in the trigger's bracket instead. For example, a Lightning Bolt kills a
lord while a Blood Artist is on the battlefield. Blood Artist's trigger reaches the stack after the
first pass. The damaged Goblins that only the lord's +1/+1 kept alive die in the second pass. Their
deaths are written into the trigger's effect half when it resolves, although they came before it.

**The first-strike damage step lost everything but its damage to players.** The collector decided
that an event was combat damage by checking that the phase name contains `COMBAT_DAMAGE`. Forge
names the first-strike step `COMBAT_FIRST_STRIKE_DAMAGE`, which does not contain it. In that step
only damage to a player opened a combat record, because that path reads the event's own combat
flag. Damage to creatures, the life changes and the deaths went to the ordinary bracket, which no
ability holds open during a damage step, so they reached no record. Gen-1 and gen-2 were both
collected this way.

**The loss left two marks on gen-2's raw shards.** A first-strike-step record exists only when a
player took damage, and it holds that damage and nothing it caused: the defending player's life
never moves. A first-strike fight between creatures alone has no record at all, so no record shows
a first striker killing its blocker before the blocker strikes back. The probe forks are collected
on another path and record the step correctly. On a sample of 40 raw shards the first-strike step
occurs in one game in ten and makes 6% of combat records.

| first-strike steps, 40 raw shards | count |
|---|---:|
| seen in any record | 361 |
| with a combat record, a player having taken damage | 282 |
| of those, with a blocked fight | 12 |
| with no combat record | 79 |

**Gen-2 repairs its built corpus and leaves the raw shards alone.**
`scripts/repair_first_strike_steps.py` adds each record's missing player outcomes from the record's
own damage events: the life loss, the lifelinker's gain, and poison for infect damage. It drops a
record holding a blocked fight in which either side strikes first, because that fight's creature
damage and deaths are gone. Gen-2's real first-strike knowledge therefore covers unblocked
attackers, and its creature-side knowledge of first strike comes from the probe forks alone.

**Damage events on a probe fork lose their source.** On a probe fork, every `damage_dealt` event
lacks `params.cause`, and damage to a creature reports `combat: false`. Observed combats carry both
correctly. The source can be recovered from the payload's `assignment_choices`. Because the source
is missing, several attackers' identical hits produce byte-identical events, which inflates the
validator's "repeats an event" check. Gen-1 and gen-2 shards both carry the gap.

### Gen-2's hooks and collectors recorded planned events as real ones, and several outcomes reached the wrong record

**Nine collector defects shaped gen-2's labels.** The gen-2 record describes each
([gen-2 record](2026-09-18-effect-model-gen2-improvements-design.md#nine-collector-defects-shaped-gen-2s-labels-and-gen-3-collects-without-them)).
The largest is legality: a block or attack candidate was asked about while the AI was still
planning, so a creature planned for one block read as forbidden for another. Others put a combat
trigger's draw into the combat record, wrote a trigger record for a tap the AI was only planning,
and gave a whole effect one note where it made several kinds of object.

**What-if legality queries were sampled before they were de-duplicated.** A what-if query is the AI
asking whether an attack or block would be legal without committing to it. In gen-2,
`--legality-rate` drew each query before identical snapshots were merged, so a question the AI
asked K times survived with probability 1 − (1 − r)^K, and blocker what-ifs outnumbered real block
decisions about five to one.

### Some records cannot be joined to the text of the ability that acted

**A charm cast through Flashback is keyed to no line.** The collector keys the chosen mode as the
Flashback keyword trait plus the mode's `option`, as in `wreck_and_rebuild.txt keyword[0]
option=0`. The converter writes `option` keys only for a charm's spell root and for saga chapter
keywords, so that key matches no line in the sidecar. Gen-2 holds one such record. Its
`build-corpus` refuses records like it as `unjoinable-key`, which is a workaround rather than a fix.

**An ability a clone gains from the card it copies cannot be keyed.** A Gigantoplasm copying
"Winter Soldier, Bucky Barnes" gains that card's "{X}: base power and toughness X/X" ability through
`AddAbilities$`. The collector's key resolution does not reach abilities granted that way, so the
records come out with an empty ability and `build-corpus` drops them. Traits a clone copies are
likewise recorded as `granted_trait`.

**Some variant records are keyed under the card tree.** About a hundred keys from the gen-2 variant
run name files like `cardsfolder/a/a_cosmos_charger_variant_5001.txt` instead of
`variant-scripts/`. They appear to be variants of Alchemy "A-" cards. No sidecar exists at that
path, so the key resolves to no text, and the record is dropped or kept without text rather than
failing the build. The cause has not been looked into.

### The random player can repeat a free activation that changes nothing

**The random player never passes while an ability is still activatable.** In one gen-2 coverage game,
the random player activated the Gigantoplasm's granted ability about 2,190 times in a single turn, at
X = 0. Each activation cost nothing and resolved to an empty change. The ability sets base power and
toughness, which sits below the creature's +2/+2 boost, so the creature stayed a 2/2 rather than
dying as a 0/0. Once such records are keyed, the corpus's per-text cap trims the repeats to a
handful. The play itself is wanted: a pointless activation, and an activation that kills the
creature, are both decisions the model should learn the outcome of.

**The snapshot may hide a creature's dependence on a boost.** After the base became 0/0 under the
+2/+2 boost, the snapshot still reported `base [2,2], boosts [0,0]`. It appears to report the
printed base and fold set-base effects into the boosts, so a creature that survives only because of
a boost looks like an ordinary 2/2. This needs checking in general, not only on this card.

### The held-out coverage round covers more than the held-out texts

**`collect-coverage --only-cards` targets every text carried only by held-out cards.** That set is
larger than the held-out texts themselves.

### Gen-2 deleted its withheld keyword instead of expanding it, and defects in the build, targets and probes shaped its results

**Every gen-2 arm deleted cascade from its input rather than expanding it.** `--withhold-keyword`
is meant to keep the keyword's token out of training and replace each occurrence with its reminder
text. The batcher removed the token before keyword expansion ran, and the flag that should have
forced the expansion was never read. A cascade keyword line therefore reached the encoder as its
`[CLS]` token alone, in training and evaluation alike. Gen-2's zero-shot slice therefore measured a
keyword with no text, not a keyword read through its definition, and it is not a baseline for
gen-3's.

**A review of `src/effects` and the probe scripts after the gen-2 runs found fifteen defects that
shaped gen-2's results, and thirteen more on paths gen-2 never ran.** The gen-2 record lists the
fifteen
([gen-2 record](2026-09-18-effect-model-gen2-improvements-design.md#sixteen-defects-in-the-corpus-build-the-training-labels-the-evaluator-and-the-probes-shaped-gen-2s-results-and-gen-3-is-built-without-them)).
Several change what a field means or how the loss weighs it.

**The observed-mana probe counted mana events rather than mana.** Its target read
`params.amount`, a field the collector never writes, so every event counted as one mana whatever it
produced
([gen-2 record](2026-09-18-effect-model-gen2-improvements-design.md#the-observed-mana-probe-label-counted-mana-events-rather-than-mana)).

## Description of the experiment

**Gen-3 sets one goal: it rebalances its training examples rule by rule, so that no keyword or
ability counts as rare in what the model trains on.** Five moves serve it, in order of how much of
the plan rests on them:

1. **An index of the corpus by the rules of the game.** A catalogue of the Comprehensive Rules says
   which rules a record can show, detectors count how many records show each, and scenarios say
   which situations illustrate each.
2. **Inputs and outputs that let the model learn each rule.** Every rule is mapped to what decides
   it and to the output trained on its outcome, and the missing ones are added together with the
   record schema. Each line is tied to its card, and each link between two cards is read as a
   relation between their slots.
3. **Training that draws records by rule.** Each rule gets its share of training when the corpus is
   built, and a record drawn for a rule trains only that rule's outputs. Drawing more of what a
   weak field needs during training is deferred to gen-4.
4. **Checkpoints judged by probes and rule scenarios**, with every output field on one scale in the
   loss.
5. **Collection that records what decides each rule**: every line of a permanent, which rules check
   a verdict failed, whose turn it is, combat as it starts, each action's state-based deaths in the
   action's own record, and gen-2's collector defects closed.

The subsections below take these in order, then the random player's share, which the per-rule counts
settle, and one option still open. [Result](#result) gives the first collection pilot and the
limits collection keeps. No gen-3 corpus has been curated and no gen-3 model trained.

### Gen-3 indexes its corpus by the rules of the game

**For each rule, gen-3 records three things.** Each answers part of the coverage gap in
[Background](#gen-2-balances-its-corpus-by-card-text-and-rule-family-so-whether-a-rule-of-the-game-is-covered-is-never-counted):

1. whether the records the collectors write can show it at all;
2. how many records in the corpus do show it;
3. which game situations would illustrate it, as a unit test illustrates one behaviour of code.

The counts feed corpus balancing and collection, and the illustrations become a test set. The
catalogue's triage is in [Background](#gen-2-balances-its-corpus-by-card-text-and-rule-family-so-whether-a-rule-of-the-game-is-covered-is-never-counted),
and its scenarios are at the end of this subsection.

**A triage pass comes first, because many rules can never appear in a record.** Sorting every rule
into observable in a record, observable only indirectly, or out of scope decides how large the
rest of the work is. A language model makes the first pass over the document, and a second checks
the first. Decisions are out of scope throughout, because the model predicts what the engine does
once they are made.

**Each mechanical rule gets a scenario: a minimal pair of boards on which changing one fact flips
its outcome.** A scenario sets a board, lists every decision already taken, and gives at least two
scenario variants, versions of the board that differ by one fact. Grizzly Bears dealt 2 damage by Shock dies; a Centaur Courser in its place survives.
Distinct mechanisms get distinct scenarios. Red Elemental Blast whose target stops being blue in
response fizzles under rule 608.2b, while Pyroblast aimed at a non-blue spell resolves and does
nothing. Both look like "nothing happened" and are different rules.

**Counting a rule needs a detector that recognizes it in a record, and each scenario says what its
detector looks for.** The scenario gives the record kind and the observable outcome, and its
contrasting scenario variant gives the near miss the detector must reject. A detector is also a coverage
counter, so the same code puts per-rule counts in the corpus manifest. Detectors range from trivial
to impossible:

| rule | how a record shows it | detector |
|---|---|---|
| 702.2, deathtouch | a combat with a deathtouch creature, and the probe forks that strip it | exists: the combat family and the probe keyword |
| 704.5f, a creature with toughness 0 dies | a zone change during the state-based check after a resolution | derivable from the effect half's events |
| 613, the order of continuous-effect layers | no field records which layer applied what; the `continuous` record shows the result | none: a model that predicts each layer's result has learned what the order decides |

**The detectors run over gen-2's corpus before any gen-3 collection.** The counts show which rules
self-play already illustrates, with a record in which the rule's effect happens and one in which it
does not. They also show which rules self-play only ever shows happening, or only ever not happening, and
which it never reaches. The order in which to fill those can follow how often each rule's mechanic appears in the
sets collection draws from.

**The counts keep aimed records apart from natural ones.** Each rule's count is split three ways:
random-player games, games between two Forge AIs, and records from collection aimed at a rule. On
gen-2's corpus the third column is empty. On a gen-3 corpus, directed forks and coverage rounds add
records for exactly the rules self-play misses. Counted with the natural records, they would make a
rule look covered by self-play when no natural game shows it. Aimed records also never become rule
tests, so a rule with only aimed records has nothing to test it on, and the third column shows
that.

**Illustrating a rule draws on three sources, in order of preference.** A situation found in a
real game comes with real decks and real decisions around it. A situation built on purpose comes
with whatever the builder chose.

1. **The collected corpus.** The detector that counts a rule also finds the records that
   illustrate it.
2. **Directed forks of live games.** Gen-2's forks already change a live game: an interventional
   resolution forces an ability onto the stack, and a damage-step probe strips one keyword from one
   creature. Directed by rule, a fork waits for a board that meets the rule's precondition and
   changes the one fact that flips its outcome. The real record and the forked one are then a
   minimal pair from a real game.
3. **Puzzle-style starting states, as a last resort.** Forge ships 372 puzzles under
   `forge-gui/res/puzzle/`, each a starting game state: life totals, the active player and phase,
   and every zone's cards with their links. Written for a rule, such a state is a unit test the
   collector could play. It serves only a rule that neither the corpus nor a directed fork reaches.

**The rule tests that judge the model come from games outside training.** If the same situations
both balance the corpus and measure the model, they stop measuring generalization. A rule's test
records are taken from games placed in the validation strata, as the knowledge probes are, and
split into a selection half and a reporting half as [the stopping
plan](#the-summed-validation-loss-disagrees-with-the-probes-over-training-and-gen-3-judges-checkpoints-by-probes-and-rule-scenarios)
describes. Collection aimed at a rule feeds training separately.

**A record whose outcome differs from its scenario's expected outcome sends the scenario back for
review, because the scenario is the likelier of the two to be wrong.** Each expected outcome is an
automated reading of the rules text and the cards' scripts, never checked against a game. Forge's
engine is mature and widely played. The review rereads the rule, the scripts and
the record, and corrects the scenario where the reading was wrong. Only a disagreement that survives
the review is a suspected Forge departure from the rules. A confirmed departure is recorded on the
scenario, and the rule's records stay out of the rule tests until Forge is patched on the hooks
branch or the departure is accepted. Where Forge plays a situation as expected, Forge's outcome and the rule's
outcome are the same, so the choice between a rule label and Forge's outcome matters only for the
rules that disagree.

**Rules could also be the pools of gen-4's adaptive sampling.** A per-rule detector gives each
record the rules it exercises, which is the same index that sampling by field needs
([gen-4 record](XXXX-XX-XX-effect-model-gen4-design.md)).

#### A directed fork needs an operation and a trigger on the live board

**Each scenario says what to look for in a game and which single fact to change.** The base variant
is the situation a detector searches for in the corpus, and the situation a board precondition
watches for on a live board during collection. Each other scenario variant's change is the perturbation a
directed fork applies to that board. The decisions are
the ones the game made, so they need no conversion.

**The scenario variants' changes have to become fork operations, and most of them add, remove or move a
card.** Each change is an English sentence. A pass classifies every change into one of ten
operations, or marks it as one no operation makes. Seven operations edit what is already on the
board:

- change a creature's power or toughness;
- add or remove a keyword;
- change a colour or type;
- add or remove counters;
- tap or untap a permanent;
- change a life total;
- replace one card with another.

Those seven leave most scenario variants without an operation. The scenario variants they leave mostly add or remove
a permanent, change a card in a hand, a library or a graveyard, or differ by a choice, a target or
the timing.
"Thalia is not on the battlefield", "a second Goblin King is" and "the top card of the library is a
land" are each one fact of the board. Three more operations make those changes:

- remove a permanent from the copied battlefield;
- put a card onto the copied battlefield;
- move a card between hand, library and graveyard, or change which card sits there.

The counts per operation show which operations reach the most rules. Gen-2's damage-step probe is
already one of them.

**Every operation edits the copy without the event a game would raise.** A removed permanent
triggers no leaves-the-battlefield ability and reaches no graveyard. A card put onto the
battlefield triggers no enters ability. A moved card counts as no draw, discard or mill. A scenario
variant describes a different board, not an event on the board, and a trigger the edit fired would
add a change no scenario variant states.

**Forcing a choice, a target or a timing in a fork is rejected, so those scenario variants keep no
operation in gen-3.** From the fork on, each player decides afresh with its own controller. Forge's AI makes each
kind of choice through its own callback: targets, modes, payment, attackers and blockers. Forcing one
choice would mean overriding that callback inside the fork's controllers, for every kind of choice a
scenario variant names. A scenario variant that differs by timing needs the fork to wait for another step, which
changes when the collector forks rather than what the board holds. Random-player games already hold
the choices Forge's AI would not make.

**The collector checks each enabled rule's board precondition at each phase boundary, the moment
interventional forks already use.** When the board meets the precondition, it forks, applies the
operation and plays the fork on. The score check every fork makes before any change still applies.
Gen-2's cap of two forks per real resolution does not fit, because a directed fork is not tied to
a resolution. Directed forks take a budget of their own instead, two per game like the other fork
kinds.

**A board precondition is a Java predicate written by hand for each rule enabled for directed
forks, separate from the rule's detector.** A detector is Python code in `effects` that reads a
finished record. The fork has to decide inside the Java worker, on a live game, before any record
exists. The precondition only decides when to fork. The fork's records are then tagged by the
detectors like any other record, so counts, budgets, the mask and the rule tests still read one
source. Only the few rules enabled for directed forks need a precondition, so the extra code stays
small.

**Three other ways to judge the live board are rejected.** Asking the Python supervisor at every
phase boundary would need a channel from the worker back to Python, which the worker protocol does
not have. Every game would also wait for a reply at every phase boundary. A small predicate language in the scenario
files would need an interpreter in both Java and Python for a handful of rules. Porting every
detector to Java would write each detector twice and let the two copies drift apart.

**Each rule forks at most once per game, at a boundary drawn at random.** At a boundary where a
rule's precondition holds, the fork is taken with that rule's own probability, drawn from a seed
per game. A common precondition holds at many boundaries of one game. Forking at the first match
would spend the budget in the opening turns, so fork records would show mostly early boards.

**A rule's fork probability follows how many records its rarer polarity still needs.** A rule has
two polarities: records in which its effect happens (`fires`), and near misses in which it does not
(`does_not_fire`). Each polarity needs the same number of records, 100 by default. The probability
is 1 while either polarity has no record, and 0 once both polarities have that number. In between it
is the share of that number the shorter polarity still lacks, and never less than 0.05. The collector recomputes every rule's probability from the
forks it has kept as the run goes on. One probability for every rule would spend as many forks on a
rule already well covered as on a rule with no record at all.

**When several rules match at one boundary, the rule with the highest probability goes first.** The
per-game budget therefore goes to the rule that needs records most. Trying rules in a fixed order
would let the earliest-matching rule take every fork and starve the others.

**Directed forks go to the rules gen-2's corpus shows rarely or with one polarity only.** The per-rule
counts over gen-2's corpus pick them. A rule is enabled when gen-2 holds fewer than 100 records in
which its effect happens, or no near-miss record at all, and one of its scenario variants has an operation.
704.5f is enabled as well, because the first pilot checks the directed forks on it. Each enabled
rule gets its hand-written board precondition.

**One coverage round deals the cards of the directed rules' scenarios.** A directed fork
waits for its rule's base board, and a rule that needs a card self-play rarely deals rarely gets that
board. `collect-coverage --wording-cards` narrows a coverage round to a list of cards, here every
card named in those rules' scenarios. The round runs beside the coverage round of cards with an
activated "any target" damage ability.

**A directed-fork record says so on the record itself.** It carries the envelope field `aimed_at`
naming its rule, the scenario variant and operation applied, and a pointer to its live twin. Every record of
a coverage or altered-card run carries `aimed_at` too, because those runs also collect situations chosen
on purpose rather than met in ordinary play. The mark travels with the record through the append-only corpus. A list of aimed run ids,
or a separate directory for aimed shards, would depend on the operator keeping it, and a corpus
rebuilt months later would lose it.

**A puzzle needs the scenario's decisions written as an action list as well**: cast, activate,
target, pay, attack, block, assign damage, pass. Whether a collecting worker can load a puzzle has
not been checked. Converting scenarios to puzzles waits until the detectors and directed forks show
how many rules are left.

#### Every mechanical or legality rule but 95 has a pair of boards that flips its outcome

**Nearly every scenario pairs a scenario variant in which the rule's effect happens with a close one in which
it does not.** Every card is named as Forge names it, and a vanilla card is preferred so that no
other ability interferes. Expected outcomes are observable only: zone moves, life, damage, counters,
power and toughness, whether a stack object resolved, fizzled or was countered, whether a trigger
fired, or whether an action was legal. Each scenario was checked against the rules text and against
the Forge script of every card it uses. Resolution and playability records carry more than half of
the scenarios.

| scenarios by record kind | count |
|---|---:|
| resolution | 646 |
| playability | 414 |
| trigger | 308 |
| continuous | 196 |
| rewrite | 94 |
| combat | 86 |
| turn action | 20 |
| all scenarios | 1,764 |

| scenario variants by polarity | count |
|---|---:|
| fires | 1,985 |
| does not fire | 1,961 |
| other, a third branch | 307 |

**Most of the 95 skipped rules describe a situation no Forge card produces.** Two instances of
rampage on one creature and mana produced as a Phyrexian symbol are examples. The rest need a
command zone or a sideboard, or have no observable difference between their cases.

**The scenarios lean on a few vanilla cards, with Grizzly Bears in about half of them.** A rule test
built from them would test the rule for Grizzly Bears only, which is why the rule tests come from
real games.

#### No scenario has been checked against Forge yet, and about 75 point at a suspected Forge departure from the rules

**Every expected outcome is a reading of the rules text and of the cards' Forge scripts.** Until
they are compared with what Forge does in the same situation, some of them are wrong at a rate not
yet measured.

**Many scenarios depend on how Forge implements the situation.** 762 scenarios carry a note about
it. Most of these notes flag engine behaviour that reading the scripts could not settle, or describe
how a card is scripted. About 90 need setup state that a starting-state file may not express, such
as a designation or a turn's history. About 75 name a suspected Forge departure from the rules, such
as connive 0 firing the "connives" trigger. `rules/FINDINGS.md` lists ten to test first.

### A rule is learnable only when the model reads what decides it and an output is trained on its outcome

**Gen-3 maps every rule to its input and output before changing either.** For each mechanical and
legality rule the map says whether an existing output is trained on the outcome, whether a record
carries the outcome with no output trained on it, or whether nothing carries it. It also lists the
deciding facts the model does not read. The scenarios make the check concrete: the difference
between a scenario variant in which the rule's effect happens and one in which it does not is the
outcome an output has to be trained on, and each scenario variant's change is a fact the model has to read. The new
outputs and input slots then follow from how many rules each would serve, and they change together
with the record schema. [Background](#gen-2s-model-can-learn-under-a-third-of-the-rules-and-reading-every-line-of-a-permanent-is-the-change-that-adds-the-most)
gives what the map finds for gen-2, and [the next
subsection](#33-new-inputs-and-22-new-outputs-would-make-all-but-77-rules-learnable) the fields it
produced.

**What rules text describes is read as lines, never as a vocabulary of effect kinds.** Forge itself
builds most lasting effects as lines. A prevention shield, "creatures can't block this turn" or
"you may cast that card this turn" is an Effect card in the command zone, holding the triggers,
statics and replacements of the spell that made it. A floating effect is therefore a card slot in
the command zone, read like a permanent, with the e vectors of the source lines that created it. A
dungeon is a card slot too, its rooms its lines. Only what text cannot say stays numeric: the
objects the effect touches, its duration, and the amount left on a shield that counts down.

**Which of a card's lines are in force is a flag on each line.** A line is active when its face is
up, its Class level is reached or its Room door is unlocked. A spell's kicker or alternative cost
is a flag on the line it was cast with, and a modal spell's choice a flag on the chosen mode.
Temporary grants become lines as well, with a keyword read through its reminder text. Their own
flag keeps them apart from printed lines, which the gate-2 keyword test needs, since it strips a
keyword from the channel that carries it.

**An altered card is read as its script, never as its printed text.** An altered card is a real card
with one parameter of its script changed, such as a protection quality or a damage amount, played in
real games to collect the polarity of a rule the real cards rarely show. Its printed text still states
the original card's numbers, so that text is false of the card being played. The model reads each
of its lines as the line's Forge script, the `Key$ value` text a card file holds, tokenized with the
same vocabulary as the prose. Every free-text parameter of the script, such as `SpellDescription$`
and `TgtPrompt$`, is dropped from what the model reads, because those parameters also state the
original card's numbers.

**A library card below the top of its library gets no card slot.** The snapshot holds such a card
only because the record's own events draw, mill or search for it. A slot for it would show the
model the very card the outcome is about, so the input would carry part of the answer. The top card
keeps its slot. What happened to a card below it stays in the outputs that count it: its player's
`cards_drawn` and `cards_milled`, and `library_events`.

**A link between two objects is a typed relation between their slots, not a flag on one end.**
What an Aura is attached to, what an attacker attacks, what a spell targets and what a permanent
exiled are each a relation the trunk's attention reads, as [the relation
plan](#every-link-between-two-slots-is-a-typed-relation-in-attention-a-lines-card-included)
describes. Names are relations too: the rules only compare names, as the legend rule does, so two
slots whose names match are related, and no name embedding is learned.

**Outputs use the existing field types and supervision.** A new output is a binary, a count, a
signed delta, a categorical or a multi-binary, supervised only by the records that carry it. An
amount is a scalar as raw plus log1p, with a thermometer where the model compares it with damage or
toughness. Outputs that belong to no card or player, such as day becoming night, need a global head
beside the created-objects head.

**A global designation block and a few per-card fields would record more than half of the 210 rules
that need new fields.**
Several of the designations come from sets that sealed pools can draw from: day and night from
Innistrad: Midnight Hunt, dungeons from Adventures in the Forgotten Realms, the city's blessing from
Rivals of Ixalan.

- **The global and player slots** hold day or night, the monarch, the initiative holder, speed, the
  city's blessing and rad counters, and per-turn counts the "this turn" conditions read: cards
  drawn, life gained and lost, permanents put into a graveyard.
- **Each permanent** gains its designations as a set (renowned, suspected, goaded, and so on), the
  X it was cast with and the values it chose. The creature it is paired with, a battle's protector
  and the objects exiled with it are relations between slots.
- **Each card** gains its subtypes, its face, whether it is a copy, its mana cost, and its printed
  loyalty and defense.

**Layer attribution, subgames, restarts and control of another player are not worth collecting.**
The `continuous` record already shows the result of every layer, and a model that predicts those
results has learned what the order decides. Subgames, the Karn Liberated restart and control of
another player are rare enough to leave out.

**The changes go in from the one that needs the least work to the one that needs the most.**

1. **Every line of a permanent**, already planned below, with the `line of` relation that ties each
   line to its card.
2. **The facts the snapshot already records.** Subtypes, faces, copy sources, names, attachments,
   attack targets and stack targets need input slots and no new collection.
3. **The collection and curation gaps.** Permanent-spell resolutions have to survive
   `build-corpus`, and attackers records are anchored to one attacker, as blockers records already
   are. Both then feed outputs that exist. An attackers record of a real declaration also records
   whether declaring the attack tapped its anchor. That trains the existing tap-state output and
   makes vigilance learnable.
4. **Outputs for outcomes the records already carry.** The resolution outcome, a player losing,
   copies, phasing, regeneration, prevention, and extra and skipped turns are each a new output over
   a record field or event that exists. The zone outcome gains the destinations it now merges.
5. **New collection with its own inputs and outputs**: the designation block, values chosen
   earlier, the objects exiled with a card, floating effects and what happened earlier in the turn.

**Turn-based actions get records of their own but stay out of the corpus.** The draw in the draw
step, the cleanup discard, untapping, untap-step phasing, the day/night flip and a Saga's lore
counter follow from the rules alone in nearly every game. A corpus holding them would spend its
budget on records whose outcome needs no ability text to predict. The collector writes them anyway,
as `turn_action` records, so the dropped-event count no longer counts them and a later generation
can train on them without collecting again. `build-corpus` writes none of them to any stratum.

**Fourteen of the 15 rules that only turn-based actions show stay unlearnable in gen-3.** The
fifteenth is the attack tap, which moves onto the attackers record. Each of the 14 has its outcome
only in a turn-based action: a creature that does not untap (Claustrophobia), no maximum
hand size (Reliquary Tower), a skipped draw (Necropotence), untap-step phasing, the day/night flip
and the lore counter. The map gives them the verdict `recorded`. Rule budgets go only to rules the
map marks `trained`, so these rules get no share and no rule test.

**Folding a turn-based action into a neighbouring record is rejected, except for the attack tap.**
A record pairs a board and an acting ability with the outcome that ability caused. A state-based
death can join the record of the action before it, because the state-based check reacts to what
that action did to the board. A turn-based action follows from the turn advancing, not from the
action before it. Folded into the last record of the previous turn, the untap would teach the model
that an end-of-turn resolution untaps every permanent. The lore counter comes closest, because it
always triggers a chapter ability, but the chapter's record would then credit that ability with
adding the counter. Declaring an attack does cause the tap that comes with it, so the attack tap
alone moves onto the attackers record.

**Running the map again over each new layout measures what the change bought.** The map is a pure
reading of the layout and the scenarios, so a rerun counts the rules each change made learnable.

### 33 new inputs and 22 new outputs would make all but 77 rules learnable

**With every planned input, output and fix, the model could learn nearly every mechanical and
legality rule, against under a third for gen-2's model.** The 77 rules left out are left out on
purpose. The counts come from merging the map's proposals into one list of gen-3 fields.

| mechanical and legality rules | count |
|---|---:|
| learnable today | 505 |
| learnable with every planned input, output and fix | 1,570 |
| left out on purpose | 77 |
| all | 1,647 |

**Every name the map proposed is merged into one list of fields, each with a slot, a shape and a
source.** The map named what each rule lacks one rule at a time, so it used many names for one
thing: a choice remembered by a permanent appeared as chosen values, a linked choice and stored die
results. Each name now maps to one field, to an extension or a fix, or to a reason it is left out.
Each rule's line in `rules/heads/` carries the fields it needs and whether it is learnable once they
are in. `rules/gen3-fields.json` holds the list and the merge, and `rules/GEN3-FIELDS.md` gives every
field's shape and the rules it serves.

| change | count |
|---|---:|
| new inputs | 33 |
| new outputs | 22 |
| existing inputs or outputs extended | 5 |
| already planned in this record | 7 |
| fixes to collection and curation | 3 |

#### The card slot takes the most new inputs, and seven only expose what the snapshot records

**The 33 inputs fall into seven places in the model's input.**

| where | inputs |
|---|---|
| card slot (13) | subtypes, face state, is a copy, is a token, pending-event details, mana cost, printed loyalty and defense, designations, X paid, chosen values, costs paid, history, order rank |
| ability-token flags (1) | active, granted temporarily, cast with, chosen |
| edges (9) | attached to, attacks, targets, source of a stack object, soulbond pair, a battle's protector, exiled with, merged with, same name |
| player slot (5) | speed, city's blessing, rad counters, monarch, initiative |
| global slot (1) | day or night |
| command-zone and library card slots (3) | floating effects, dungeons, the top card of a library an effect touches |
| acting-ability slot (1) | die rolls and coin flips, taken as given |

**Seven inputs need no new collection.** Subtypes, whether a card is a copy, whether it is a token,
the same-name edges, and what a card is attached to, attacks or targets are already in the
snapshot. Face state and pending-event details are partly there.

**Chosen values, line flags and history are the inputs the most rules need.** A rule counts for an
input it needs through another one: every rule that needs floating effects needs every line of a
permanent as well.

| input | rules needing it | rules for which it, with what it requires, is the whole change |
|---|---:|---:|
| chosen values | 119 | 35 |
| line flags | 115 | 24 |
| history | 91 | 29 |
| subtypes | 90 | 14 |
| order rank | 66 | 6 |
| designations | 61 | 15 |
| face state | 57 | 31 |
| floating effects | 57 | 38 |

Every line of a permanent, already planned, still leads all of them: 573 rules need it, and it is
the whole change for 166.

#### The new outputs are each small, and most train on a field the records already carry

**Copies, designation changes and the face a card ends on are the outputs the most rules need.** No
new output serves more than 40 rules. A player losing and a spell fizzling serve fewer, but for more
of their rules they are the whole change.

| output | rules needing it | rules for which it, with what it requires, is the whole change |
|---|---:|---:|
| copies of spells and permanents | 40 | 4 |
| designations changed | 39 | 4 |
| face after a face change | 33 | 8 |
| cost adjustment | 30 | 4 |
| player state changed (monarch, initiative, dungeon, speed) | 27 | 2 |
| game lost | 26 | 20 |
| combat status changed | 20 | 7 |
| resolution outcome | 18 | 10 |

The other 14 outputs serve between 2 and 19 rules each. The five extensions change existing outputs
and inputs. The largest is the zone outcome, which 64 rules need to tell apart the destinations it
now merges. Seventeen of the 22 outputs need no new collection, because the records already carry
the event or field they would be trained on, and three more need it only in part.

**Four outputs take a shape other than the one the map named.** They are a player losing, a cost
adjustment, a base power and toughness change, and the legality of an attack target. The [gen-3
spec](../specs/2026-10-30-ability-effect-model-gen3.md#112-new-outputs) gives each its shape.

#### The 77 rules left out are subgames, casual mechanics, engine procedure and banding

**No left-out rule needs a field the design meant to keep.** Subgames and the restart of the game
(Shahrazad, Karn Liberated) and controlling another player (Mindslaver) leave out 20 rules.
Attractions, sideboards and other casual mechanics leave out 17, procedure in the middle of an
action, such as the order of pending extra turns, 15, and banding 8. The rest are characteristics
the input already shows with no change to predict, such as a colour derived from a mana cost, and a
few names of one or two rules. A rule can fall in more than one group. `rules/GEN3-FIELDS.md` lists
each with its reason.

### Drawing more of the records a weak output field needs is deferred to gen-4

**Gen-3 rebalances by rule when the corpus is built, and adds no controller that reacts to a weak
field during training.** The fields [Background](#some-output-fields-stay-weak-while-the-others-improve)
finds weak stay a gap gen-3 does not close. The [gen-4 record](XXXX-XX-XX-effect-model-gen4-design.md) carries the plan: the
established methods, four mechanisms from a loss weight per field to an index over the whole corpus,
and the five constraints any of them has to meet.

### A record drawn for a rule trains only that rule's outputs

**A record drawn extra times for one rule also repeats every other label it carries.** A trample
combat drawn three extra times to balance rule 702.19 also teaches damage taken, life change and
the gate three extra times. None of those outputs was short of records. Rebalancing by rule would
therefore unbalance the outputs it did not target. Multi-label learning calls this label
co-occurrence: oversampling an example for a rare label oversamples the common labels it carries.

**Gen-3 starts with a hard mask: a record drawn for a rule trains that rule's outputs and nothing
else.** The map of rules to outputs names each rule's outputs, existing and new, so the mask needs
no labelling by hand. The rebalancer knows which rule it drew a record for once the detectors tag
each record with the rules it shows. A record drawn at its natural share, for no rule, keeps every
output. Gen-2 already has the mechanism: the loss skips a field the record says nothing about, and
the verdict head takes a mask per column. Fine-tuning a language model uses the same technique when
it leaves the prompt out of the loss.

**The corpus build reads the map once and freezes each rule's outputs into the corpus manifest.**
The map reruns after every change to the input layout or the output heads. If the corpus build,
training and the freeze of the rule tests each read the map when they start, a rerun between them
would give one corpus its rule budgets from one map and its mask from another. A resumed run could
also change its mask partway. The manifest therefore holds each tagged rule's verdict and outputs
with the map's content hash. Budgets, the mask, the rule tests and evaluation read only the
manifest, and the checkpoint records the hash. A new map reaches training only through a new
corpus build.

**A rule tag names its entities in two roles: what the rule's condition reads, and where its
outcome falls.** Deathtouch reads the creature that has it, and its outcome is the death of the
creature that creature fights. Lifelink reads the creature that has it, and its outcome is its
controller's life. A detector that named only one of the two would point the mask and the rule
tests at the wrong creature for one of them. The condition entities are the keyword's carrier, the
acting source and its targets, or the object a state-based check judges. The outcome entities are
where the record's targets place the outcome: the creature destroyed, the player who gains life,
the player who discards. One entity can hold both roles, as a creature dying to its own toughness
does. A tag whose outcome is an absence, such as a token the battlefield forbids, names condition
entities only.

**The gate stays on for the rule's entities in both roles.** When a rule's effect does not happen,
the model usually learns it as an entity left unaffected. A creature that survives Shock has no
event, and its only label is the gate at zero. Masking the gate would remove the negative half of
every minimal pair. The gate trains at the condition entities too. At the deathtouch creature it
says whether that creature was itself damaged or destroyed in the same combat.

**A rule test reads the rule's outputs at its outcome entities, and only outputs its records
carry.** A trigger record holds whether the trigger fired, and what the trigger then does arrives as
its resolution's record. A rule test reading a trigger rule's life change on the trigger record
would compare predictions with no target behind them. The corpus build therefore records, per rule,
the outputs at least one of its tagged records carries, and calls them its effective outputs. The
mask and the rule tests read those alone. A rule left with none is named untested rather than
scored on outputs nothing supervises.

**The mask removes the bias in the labels, not in the boards.** The trunk still reads the boards a
rule's copies bring, such as many infect boards when infect is rebalanced. That skews what the
model reads, not what it is told the answer is, and training on varied boards limits it.

**The rule's own outputs train at full weight on every copy, so a rebalanced rule counts more in
training than its natural share.** The model then learns too high a base rate for a rebalanced
rule's outcome. Gen-3 accepts that shift, as gen-2 accepted it for the lethality copies. Checkpoints
are judged by probes and rule tests that rank outcomes, and a shifted base rate leaves a ranking
unchanged. Calibration stays a reported number.

**An importance weight on the rule's outputs is not taken.** The calibration constraint of the
[gen-4 record](XXXX-XX-XX-effect-model-gen4-design.md) weighs every copy of a record by its natural
share divided by the number of copies drawn. A record drawn d times at that weight adds up to its
natural weight. The rule's labels would then count exactly as often as without rebalancing, and
the extra copies would only repeat the same boards at a lower weight.

**A soft mask replaces the hard one if the hard mask is shown to cost the other outputs.** Under
the soft mask, a record drawn k times keeps its other outputs at weight 1/k on each copy. Its
copies then add up to one natural example for those outputs, and no correct label is thrown away.
The hard mask is the soft mask with that weight at zero.

**A record from a directed fork is a natural record, so the mask never applies to it.** The fork plays
a real board on under Forge's rules, so every label it carries is a correct outcome. Its copies
within its natural share train every output, as any collected record's do. Only the copies that
rule budgets add to it carry a rule. The record's `aimed_at` field keeps it out of the rule tests
and changes nothing else.

**The cost to look for is in the outputs the mask switches off on added copies.** A rule with few
natural records gets many added copies, and under the hard mask each of them trains that rule's
outputs alone. The sign is an output the mask switches off on many records staying weak. The test
is two arms on the same corpus, one per mask. If the soft-mask arm scores the switched-off outputs better on the
card-disjoint validation while the rule tests score the same, the hard mask is costing them data,
and the soft mask replaces it.

**A thresholded loss on the extra copies is a third stage, tried only if the soft mask still pulls
the other outputs.** A copy's other outputs then train only where the model is clearly wrong. Below
a threshold of error they get no gradient, and above it a small one. A duplicate then stops pushing
its labels once the model has learned them, which is the pressure oversampling adds. It still
corrects the model where the board shows something the model gets badly wrong. The established
forms are the dead-zone losses: the hinge loss, and the ε-insensitive loss of support vector
regression. Focal loss is the smooth form. It scales the loss by (1 − p)^γ, where p is the
probability the model gives the correct answer.

**The threshold applies to the extra copies only.** The natural copy of each record keeps the full
loss, so the other outputs' calibration is still set by records at their natural share. A dead
zone on a probability would otherwise teach the model to stop at the threshold, and focal loss is
known to shift calibration. A record whose natural share is zero, written only because a rule
budget drew it, has no natural copy. Whether its other outputs get the threshold or one pass at
full loss is left to this stage.

**The thresholded loss has settings the soft mask does not.** Each output type needs its own
meaning of clearly wrong: a probability for binary and categorical outputs, a tolerance for counts
and deltas. A base weight comes on top. Two arms with different thresholds differ in what each
output effectively trained on, which makes them harder to compare.

### A rare wording of a common effect needs examples of its own, and field weighting cannot see it

**Gen-3 supplies the activated pings [Background](#a-rare-wording-of-a-common-effect-gets-few-examples-and-field-weighting-cannot-see-it) finds short with a coverage round aimed at the wording.**
The round plays cards with an activated "any target" damage ability, so their records gain creature
targets beyond the ones the AI chooses. It is the only one of three candidates that adds records
Forge played.

- **Per-rule rebalancing with cells that cross a rule with the kind of ability exercising it is not
  taken.** Rule 115, targets, crossed with activated abilities would give these pings a quota of
  their own, but the quota repeats the same 45 boards.
- **Retargeting copies are not taken.** A copy that hands the ping to another creature on the board
  would show the gate new boards, but its damage and death would be labelled by the rule rather
  than played by Forge.

**The measure is gen-2's toughness sweep.** Its activated damage records should give the same gate
read with "any target" and with "target creature". Probes that pick training records should also
drop repeated rows: the curated corpus writes a rare text's records several times, and gen-2's
boundary chart counted three Suffocating Blast resolutions as twelve of its 40 rows.

### The summed validation loss disagrees with the probes over training, and gen-3 judges checkpoints by probes and rule scenarios

**Gen-3's control score is built from probes and rule scenarios.** The control score is what
stopping reads and what picks the checkpoint the run keeps. Gen-3 builds it from the model-level
knowledge probes, the damage, combat and evasion grids, and the frozen rule tests of the rules
index. Every input is a forward pass, so nothing is trained to compute it. Built per rule, the score
follows the balance training aims for rather than how often a situation happens in self-play. It
answers the disagreement [Background](#the-validation-loss-is-too-noisy-to-stop-on-and-it-disagrees-with-the-probes-about-which-epoch-is-best)
shows.

**Stopping reads the score of an exponential moving average of the weights.** Training keeps a
running average of the parameters, each step moving it a small fraction toward the current weights,
and validation scores the average. The average is less noisy than any single epoch's weights. It
is also usually a slightly better model, so it is both what stopping reads and what the run keeps.
The average spans about one epoch of steps and starts once the learning-rate warmup ends, so the
random initial weights never enter it. `resume.pt` carries it.

**Every output field counts equally where a loss enters the score.** Each field is scored by its
explained deviance, and the score reads the mean over the fields.

- **A field with almost nothing to learn is left out of the mean.** A field whose constant
  prediction already has a tiny loss, such as `poison_delta`, has an explained deviance that swings
  widely on a few records. A field enters the mean only when its constant-prediction loss is above
  a floor of 0.04 nats, where gen-2's output fields turn noisy
  ([the floor](#the-deviance-floor-is-004-nats-where-gen-2s-output-fields-turn-noisy)).
- **An equal mean rewards a weak field going from 20% to 30% as much as life going from 80% to
  90%.** That is the intent, but it lets a weak field's noise steer stopping, which makes the
  smoothing more necessary, not less.

**The score's components are rescaled before they are averaged.** The knowledge probes are mostly
AUC, where 0.5 is chance. Some are R², the field mean is an explained deviance, and the grids
measure an error. Each component is rescaled so that 0 is no better than its baseline and 1 is
perfect. The knowledge probes, the grids, the rule tests and the field mean then count equally.
Within the rule tests, each rule counts equally. A rule test is scored as an AUC: how well the
predicted outcome ranks the records where it happens above those where it does not. A record
matching a third-branch scenario variant is neither a case where the outcome happens nor one where it does
not, so the AUC cannot rank it, and the rule tests leave it out.

Gen-4's adaptive sampling would compute the same per-field scores on training records
([gen-4 record](XXXX-XX-XX-effect-model-gen4-design.md)).

**The probe sets grow, and a selection half picks while a reporting half measures.** Choosing the
best of many epochs on a score favours the epoch whose noise happened to help, so the chosen
epoch's score overstates it by an amount that grows with the noise. More probe records shrink that
noise. Selecting and reporting on the same records would still flatter the chosen epoch, so each
probe set and the rule tests are split in two. One half picks the checkpoint, and the other half
reports it. With the sets enlarged, each half can be as large as gen-2's whole set.

**Only the encoder leaves training, so a run keeps one checkpoint, chosen on both validation
strata.** The game-playing agent reads `e` and nothing else. The trunk and heads exist to train the
encoder and to score it. They read the `e` of their own epoch's encoder, so the parts of a
checkpoint cannot come from different epochs. The two strata measure the encoder from two sides.
The card-disjoint stratum asks how well `e` describes texts it never trained on, which a new set
brings. The game-disjoint stratum asks how well it describes known cards in situations it never
trained on, which is most of what the agent sees. Neither side is known to matter more to the
agent, so the control score weighs the two evenly by default.

**Three other designs are not taken:**

- **A moving mean of the last three epochs' scores.** Patience would count epochs without a new
  best mean, and the kept checkpoint would be the middle epoch of the best window. It smooths the
  reading but keeps one epoch's weights, with their noise.
- **Stopping on discrimination with calibration fitted afterwards.** It would score each field by
  AUC or rank correlation and fit one temperature per field after training. It changes the measure
  without measuring the questions that matter more directly than the probes do. Calibration stays
  a reported number.
- **A fixed schedule that keeps the last epoch.** It would end every run with a tenth of the
  learning rate and keep the last epoch, as gen-2's runs B64 and B128 suggest works. It avoids a
  poor measure instead of replacing it with a better one.

#### The deviance floor is 0.04 nats, where gen-2's output fields turn noisy

**Below a constant-prediction loss of about 0.04 nats, nearly every output field's explained
deviance is unstable, and above it most fields are steady.** The floor decides which fields the
control score leaves out of its mean, and below which the training loss stops dividing by a smaller
number. A field counts as noisy here when its explained deviance moves by more than 5 points between
two consecutive epochs in either of gen-2's two 256-wide continuation runs, over each run's last
five epochs. Every floor from 0.037 to 0.045 splits the fields the same way, and 0.04 is taken as
the default.

| floor, constant-prediction loss in nats | noisy fields at or below it | noisy fields above it |
|---:|---:|---:|
| 0.03 | 4 of 5 | 7 of 30 |
| 0.04 | 7 of 8 | 4 of 27 |
| 0.06 | 9 of 13 | 2 of 22 |
| 0.174 | 11 of 25 | 0 of 10 |

**A floor at the largest constant-prediction loss among the noisy fields is rejected: it would be
0.174, which leaves out most of the steady fields.** That loss belongs to `blocker_legal`, noisy in
both runs. A floor there leaves out `min_blockers`, `tap_state`, `cards_drawn` and most of the mana
deltas, whose explained deviance barely moves. Noise does not rise steadily as the constant-prediction loss
falls: `blocker_legal` and `poison_delta` are noisy among steady neighbours, and the break comes
far lower.

**At 0.04, the fields left out are the unstable or negative ones, and four noisy fields stay in.**
The fields left out include the charge and −1/−1 counter deltas, `types_lost`, `keywords_lost` and
`library_events`. The four noisy fields kept are `blocker_legal`, `poison_delta`, `mana_delta_c` and
`types_gained`; only the first two are noisy in both runs. The averaged weights damp the
epoch-to-epoch movement the measure counts, so it overstates the noise a gen-3 run will see.

**The losses are gen-2's, so the count fields' constant predictions are Poisson.** A negative
binomial fits a count field at least as well as a Poisson, so under gen-3 a count field's
constant-prediction loss can only fall. The floor then leaves out no fewer count fields than this
measurement shows.

**The numbers come from the training logs of the two runs.** They are
`models/effects/runs/2026-10-gen2-e256-lethality-ext20/train.log`, epochs 49 to 53, and
`models/effects/runs/2026-10-gen2-e256-lethality-lr0.1/train.log`, epochs 69 to 73. Each epoch's
line gives every field's card-disjoint explained deviance, and each run's "Constant-predictor floor
(card-disjoint)" line gives the constant-prediction losses.

### Gate 2 reports how much of the right move each damage-step keyword produces

**Gate 2 also measures how far a prediction moves when a keyword is removed, against the move the
keyword's rule gives.** Gate 2 is the evaluation's check that the model learned the eight
damage-step keywords: first strike, double strike, deathtouch, lifelink, trample, indestructible,
wither and infect. It reads each real combat of the game-disjoint games twice: once as it
happened, and once with one of those keywords removed from one creature. It counts how often the
prediction moves the way the keyword's rule says. A count of directions passes a model that moves
the right way by a small fraction of the right amount. Gen-3 therefore also reports, per keyword,
the share of the right move the model makes.

**The right move comes from the record's own events.** A combat record holds each damage event
with its source, after prevention. Removing lifelink from a creature that dealt 2 damage should
lower its controller's predicted life gain by 2. Removing trample should take away the damage that
reached the defending player. Removing deathtouch, first strike or indestructible should move the
predicted chance of a death all the way to or from certain. Two other sources are not taken:
- The board's numbers alone, as the combat grid reads them, give a move the record contradicts
  where a prevention effect that is not a permanent stopped the damage, or where a trampler's
  controller assigned all its damage to the blockers.
- The probe forks give Forge's own outcome without the keyword. They exist only for the combats
  the collector chose to probe, and a fork plays both damage steps where gate 2 reads the
  first-strike step alone, so they cannot size first or double strike.

**Each combat scores the share of its right move, and the shares are averaged.** The share is the
predicted move divided by the right move: 1 is the full move, 0 means the keyword is ignored, and a
negative share is a move the wrong way. Every combat counts once, as in the count of directions.
Each effect reports its mean share, a standard error clustered by game and its quartiles, and a
keyword's share is the mean of its effects' shares. A combat whose right move is 0, such as a hit
prevented in full, has no share. It is counted apart, with how far the prediction moved anyway. A
ratio pooled over all combats is not taken, because it weighs a 7-power lifelinker seven times a
1-power one. An error scaled as the grids' scores are is not taken either, because it cannot tell
an overshoot from an undershoot.

**The share is a report line and decides nothing.** Gate 2's verdict still counts directions
alone, and the control score does not read the share. Making the share a control-score item needs
gate 2's combats frozen into the selection set, the fixed records the control score is computed
on, and one more forward pass each epoch. It is left to gen-4.

**A separate check compares the model's move with Forge's on the probed combats.** A probe fork
and its real combat differ only in the keyword, so the difference between their outcomes is the
move Forge made. The check reports how far the model's move is from Forge's on each keyword the
forks can measure.

### The training loss puts every output field on one scale, with amount distributions that fit

**Each field's loss is divided by the loss of its constant prediction.** After the division, a
field counts by the share of its constant prediction's loss that remains, 1 when it has learned
nothing. This is the training-side twin of the explained deviance the control score reads. A field
with almost nothing to learn, such as poison, needs a floor on its constant-prediction loss, or its
noise is amplified. Per-rule rebalancing does not make the division unnecessary: with every rule
equally represented, a yes-or-no field on every card and a life-change amount still sit on
different scales.

**Amounts are scored by a negative binomial, which allows more variance than its mean.** It adds
one dispersion parameter per field to the Poisson head it replaces. The constant prediction the
division uses is computed with the same distribution, so the two changes combine. A distribution
over bins of the amount is not taken: it needs a bin layout and an output per bin.

**Rule-labelled copies could fill the gaps the real data leaves, and gen-3 waits for the rules
index before building any beyond the protection copies.** Gen-2's lethality copies redraw the amount
and the toughness of a qualifying damage spell and label the death by the rule. Where the rules
index finds a rule with too few qualifying or varied real records, copies of the same kind could
supply them. Which rules need them is unknown until the detectors count each rule's records, so
gen-3 keeps gen-2's lethality copies and adds only the protection copies. The combat copies among
the open options are one candidate.

**Two designs are not taken:**

- **Learned field weights**, such as uncertainty weighting. Each field's weight is trained along
  with the model, and a field the model finds hard ends up weighted down, which works against the
  per-rule rebalancing.
- **Label smoothing on the gate.** It would cap the gate's confidence, the main cause of the loss
  rise. Once checkpoints are judged by probes, that confidence no longer misleads the choice.

### The snapshot should list every line of a permanent, not only its spell and activated abilities

**`printedKeys` and `grantedAttached` add the card's live triggers, static abilities and
replacement effects**, through `getTriggers()`, `getStaticAbilities()` and
`getReplacementEffects()`. Reading Forge's live lists respects a creature that has lost its
abilities, which reading the card's sidecar at training time would not. Abilities a permanent gains
from another permanent's static, such as a lord granting a mana ability, still appear nowhere, and
are listed in the same change. A board-heavy record then encodes more texts per step, so training
slows somewhat.

**Gen-2's board-abilities ablation is the baseline.** It scores each gen-2 arm on legality
restricted by a non-keyword static and on resolutions with a replacement on another permanent,
beside controls of the same kinds. A gen-3 model that reads the new lines should close those
subsets' loss toward their controls, and noise in its card slots should start to cost something
there.

### Every link between two slots is a typed relation in attention, a line's card included

**Each link is a directed relation type, and each type adds a learned vector to a key and to a
value.** When slot i attends to slot j, the key of j gains the vector of the relation from i to j
before the score is taken. The value of j gains a second vector of that relation before it is passed
to i. The key vector lets whether i attends to j depend on the relation and on what both slots hold.
The value vector makes the message say what kind of partner sent it, so a creature receives its
blocker's information as a blocker's. Several relations on one pair add as vectors. The mechanism
is relation-aware self-attention, introduced for relative word positions by Shaw, Uszkoreit and
Vaswani, [Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155)
(NAACL 2018), and applied to typed relations over a graph by Wang et al., [RAT-SQL: Relation-Aware
Schema Encoding and Linking for Text-to-SQL Parsers](https://arxiv.org/abs/1911.04942) (ACL 2020).
Gen-3's first model has this trunk, so no gen-3 checkpoint is trained without it.

**A card's lines are tied to it by the `line of` relation.** It links a card slot with each of its
ability slots, in both directions, and links the lines of one card with each other. A charm's mode
slots are tied to their root by `mode of`. The trunk then knows exactly which card each line sits
on, and reads the card's own lines as its own.

**A link gets a relation type of its own when the rules give it behaviour no line states, or when
the text that gives it meaning sits at the other end.** A band of attackers is blocked as one, and
no line says which creatures formed it: the attack declaration did. "Exiled with Oblivion Ring" is explained by the host's text,
while a ciphered card's own text acts through the creature it is encoded on. Every other link
shares a type with its family, and the line that made the link says what it means. The number of
types is limited by data rather than by cost. A type the corpus rarely shows learns poorly, so a
rare link learns better inside a family. Whether a family needs splitting cannot be known before
training, so the first trained model decides it.

**A link made by an ability points from that ability's line, not from its card.** Rule 607 links an
exiled card to the ability that exiled it. A card with two pairs of linked abilities then shows
which pair each exiled card belongs to. Forge's `getExiledWith` returns a card, so the collector may
have to record the exiling ability itself. The same holds for a card or player an ability chose.

| family | examples | Forge source | relation, one type per direction |
|---|---|---|---|
| a card's own lines | a card and its abilities, a charm's modes, the cards of a mutated or melded permanent | the entity each ability slot is built from, `getMergedCards`, `getMeldedWith` | line of, line of the same card, mode of, merged with |
| attachment | Aura, Equipment, Fortification, bestow, reconfigure, a Curse on a player | `getAttachedTo`, `getPlayerAttachedTo` | attached to |
| combat | attacks, blocks | the combat status | attacks, blocks |
| | banding | `Combat.getBandOfAttacker` | in band with |
| | a lure, "must block" | `getMustBlockCards` | must block |
| | goad | `getGoaded` | goaded by, from a card to a player |
| the stack | targets, a source, the object a trigger is about | each stack object's targets and source, the triggered object | targets, source of, triggered by |
| statics and floating effects | an anthem, "creatures can't block this turn", Exploration raising its controller's land plays | a new snapshot field per static line and floating effect, listing the cards and players it applies to; `getEffectSource` | affects, created by |
| delayed effects | "return it at the beginning of the next end step", Sneak Attack's sacrifice | the objects a delayed trigger holds | pending on |
| linked by a line's text, rule 607 | Oblivion Ring, Banisher Priest, champion, imprint, hideaway, Forge's lasting remembered objects | `getExiledWith`, `getImprintedCards`, `getUntilLeavesBattlefield`, `getRemembered` | linked by text, from the line |
| an exiled card acting through a permanent | cipher, haunt | `getEncodingCard`, `getHaunting` | bound to, from the exiled card to the permanent |
| control and ownership | controls, owns | `getController`, `getOwner` | controls, owns |
| | Control Magic, "for as long as" | `getGainControlTargets` | control granted by |
| copies | a Clone, a token copy, a copied spell | `getCopiedPermanent`, `getCloneOrigin` | copy of |
| pairs and protectors | soulbond, a battle's protector | `getPairedWith`, `getProtectingPlayer` | paired with, protects |
| an object chosen | "choose a creature", Stuffy Doll's chosen player, the player a gift is promised to | `getChosenCard`, `getChosenPlayer`, `getPromisedGift` | chose, from the line |
| this turn's history | Sengir Vampire, a creature that blocked or was blocked this turn, crewed or saddled this turn | `getDamageHistory`, `getBlockedThisTurn`, `getCrewedByThisTurn`, `getSaddledByThisTurn` | damaged this turn, fought this turn, crewed by |
| names | the legend rule | the names in the snapshot | has the same name |

**A mutated or melded permanent's cards all contribute their lines through `line of`.** The merged
permanent has every line of every card under it, so no separate relation carries the abilities.
`merged with` stays for which cards leave the battlefield with it.

**Cost history needs no relation.** Devour, delve, convoke, emerge and exploit are read through a
number, as in "for each creature devoured", so a count on the card is enough.

**Which of Forge's remembered objects are links is left to planning.** Forge's scripts use the
remembered list as scratch space, and many abilities clear it once they resolve. Only an entry that
outlives its resolution is a link, and the rule that tells the two apart is settled when the
collector is planned.

**Each gen-2 feature that describes a link gains its relation, and keeps its own value where the
relation cannot carry it.** A relation names the partner but carries no number. Attention takes
weighted averages, so it cannot count partners reliably, and menace turns on the number of
blockers. A bit about the acting ability or the acting player stays as the plain answer to the
question the record asks.

| gen-2 feature | relation | the feature |
|---|---|---|
| card is attacking | attacks, to the player, planeswalker or battle attacked | kept |
| card is blocking | blocks | kept |
| attacker became blocked | blocks | kept: it stays set after every blocker has left, when no relation is left |
| number of blockers | blocks | kept: attention cannot count |
| card is attached | attached to | replaced: the relation says the same and names the partner |
| card or player is a target of the acting ability | targets, from `[ACT]` | kept |
| card is the acting ability's source | source of | kept |
| controller is the acting player | controls, from each player slot | kept |
| stack object's number of targets, divided amounts and up-to counts | targets, from the stack object | kept: a relation carries no number |
| charm-mode flag | mode of | kept: it marks a mode line among the card's lines |

**How the collector lists what each static affects on every snapshot has to be established.** The
`continuous` collector already computes it, one static at a time, by recomputing the board without
that static. Running that for every static on every snapshot would be too slow, so the field needs a
cheaper reading of Forge's layer state.

**The probes measure what the relations add.** Noise in the card blocks' ability slots should start
to cost something. Gen-2's combat grid reads only combats with one blocked attacker, and gen-3's can
read combats with several. A probe that destroys an anthem should predict the deaths of exactly the
damaged creatures the anthem kept alive.

**Five alternatives are not taken:**

- **A learned scalar per relation type and head, added to the attention score**, as Graphormer
  does for graph edges (Ying et al., [Do Transformers Really Perform Bad for Graph
  Representation?](https://arxiv.org/abs/2106.05234), NeurIPS 2021). It changes how much a slot
  attends to its partner, not what it receives, so the kind of relation reaches the receiver only
  through the partner's content. The trunk's four heads cannot each specialise in one of some fifty
  directed types. Summed scalars are ambiguous, since 0.8 can be 0.3 + 0.5 or eight times 0.1.
- **A random group id per card, drawn for each record and added to the card's slot and its lines.**
  It would tie lines to cards without a custom layer. It adds to every slot a random vector the
  model has to learn to ignore, and the model has to learn to match equal ids, where `line of`
  states the pairing exactly.
- **Group ids for every link.** A slot carries one group id, and the links are many to many: a
  static changes many permanents, and a permanent can be changed by several statics. Several ids
  summed on one slot bring back the ambiguity of the scalars.
- **An embedding of each card's place on the board.** It gives the order of the cards a meaning
  that the game does not.
- **A card slot holding the board position of its partner**, such as the attacker a blocker blocks.
  It carries one partner per feature, and the model has to learn to match the position against the
  other slot's.

**Each layer and each head has its own relation vectors, a key vector and a value vector per
type.** A key vector is added to a key, and each layer and each head computes its keys with its own
projection. A vector shared by the six layers would therefore be added into six unrelated spaces.
Shaw et al. use a separate table per layer in both their models, and per head as well in the
smaller one (§4.1). They share vectors across heads elsewhere to save memory, because they store a
vector for every pair of positions (§3.3). Gen-3 stores one per relation type, so its tables total
about 150,000 parameters, at about 50 directed types, 64 dimensions per head, 4 heads and 6 layers.
Separate layers can also weigh the relations differently: an early layer can gather a card's lines
through `line of`, and a later one combine its blockers and the statics affecting it. Each vector
is one head wide, as in Shaw et al. The tables start at zero, so the new trunk starts out computing
what the stock layer computes, which the equivalence test below relies on.

**The value vectors stay, and one run with them held at zero tests what they add.** In Shaw et
al.'s translation ablation, the key vectors carry the whole gain, and the value vectors add nothing
(§4.3, Table 3). BLEU is the standard translation score, higher being better.

| key vectors | value vectors | BLEU, English to German |
|---|---|---:|
| yes | yes | 25.8 |
| yes | no | 25.8 |
| no | yes | 25.3 |
| no | no | 12.5 |

The authors expect value vectors to matter "for tasks where information about the edge types
selected by a given attention head is useful to downstream encoder or decoder layers" (§3.1). Gen-3
is such a task, since a creature has to know that a message came from its blocker. RAT-SQL ties each
key vector to its value vector (§3), which would halve a cost that is already negligible. The run
with the value vectors held at zero is compared on the anthem probe and the combat grid.

**The relation terms cost one product per relation type, not per pair.** The key term is computed
once for each slot and each relation type and then looked up for each pair. The value term sums each
slot's attention weights by relation type and multiplies them by the value vectors. Both scale with
batch × slots × relation types. The value term needs the attention weights explicitly, so the trunk
replaces `nn.TransformerEncoderLayer` with a layer of its own. The trunk is small beside the ability
encoder, so explicit attention should cost a small share of a step. Shaw et al. measured a 7% drop
in steps per second, at unchanged model and batch sizes (§3.3). Step time and peak memory on one
fixed shard, before and after, measure gen-3's cost.

**The custom layer is written test first, because its mistakes train without an error.** A
transposed relation matrix or one built in a different slot order still lowers the loss. Five tests
guard it:

- With both relation tables at zero and the weights copied from `nn.TransformerEncoderLayer`, the
  layer reproduces the stock layer's outputs and gradients in fp32.
- Permuting the slots and the relation matrix together permutes the outputs the same way.
- A relation set from i to j changes the output of i and not of j.
- On a toy task that only the relation can solve, such as reading a feature of the partner among
  identical-looking slots, a small model learns with the relation and stays at chance with the
  tables at zero.
- The anthem probe above passes on real records.

### Gen-3 is 256 wide throughout, `e` included

**The ability encoder, `e` and the trunk are each 256 wide.** Gen-2 kept the encoder and the trunk
at 256 and swept the width of `e` over 64, 128 and 256. Its 256-wide continuation checkpoints come
closest to the rule on the scorecard on average
([gen-2 record](2026-09-18-effect-model-gen2-improvements-design.md#the-64-wide-and-256-wide-runs-split-the-measures-and-the-128-wide-runs-trail-on-the-probes-at-every-stage)).
Gen-3 adds inputs, output fields and relation vectors, and each needs room in the same vectors. The
sweep trained one seed per width and could not tell a width effect from a seed effect, so the
choice rests on the room gen-3's additions need more than on a measured gain.

### A keyword with a Forge script gets its own `e`, and keeps its flag only where other text names it

**Every keyword whose fragment Forge can produce gets a line, and so an `e`, in its card slot.** The
fragment need not be printed on the card: the factory's copy, attached at runtime, is the line. The
snapshot fix in the section above reads it with the rest of the card's statics and triggers, and
with each instance's own value, such as annihilator 2 or ward {2}. Two collector rules make that
happen. A trait Forge marks `Secondary$ True` is kept rather than skipped. Its provenance key names
the keyword line the card prints, so the sidecar joins it
([keywords](#keywords-reach-the-model-only-as-flags-so-it-infers-what-each-one-does-from-outcomes-alone)).

**A keyword keeps its flag where other text tests for it by name, or where the engine still checks
it.** A keyword plays two parts. One is what it does, which the fragment carries. The other is a
property other text tests. Flying's own fragment asks whether the blocker is `withoutFlying`, and
"destroy each creature with flying" and "creature without flying" ask the same. A flag answers that
in one bit, where an `e` would make the trunk recognise a flying line from its vector. Flying,
horsemanship and every other keyword a selector names therefore keep their flag beside the new line.

**A hybrid keyword keeps its flag too.** Where the engine checks a keyword by name as well as
running its fragment, the fragment does not carry the whole keyword. Protection is the case to
check: its fragment prevents damage and forbids blocking, targeting and attaching, and the engine
may still test it elsewhere. Only a scripted keyword that no selector names and the engine never
checks loses its flag. The list follows from the selectors in Forge's card scripts and the keyword
checks in its engine code.

**A keyword with neither a flag nor a fragment keeps the reminder-text fallback.** For a known
keyword the engine implements, the flag is exact, and a text would hold nothing the flag does not. A
new set's keyword that the engine implements has no flag slot, and its reminder text, which an
unknown keyword already expands to, is the only signal the model gets.

**Gen-2's evasion grid is the measure.** With flying's fragment in the attacker's `e`, a flying or a
reach blocker should lift the predicted block against a flyer, and a horsemanship blocker should
lift it only against a horsemanship attacker. The flying row's ranking should rise from near chance,
and the horsemanship blocker's lift against flying and fear attackers should fall.

### The model has to learn every rule that depends on whose turn or which step it is, and collection records which check decided each one

**Gen-3 computes all three verdict bits in the collector, from the rules alone, for both players.** The
AI's hook passes only the candidate, before the AI evaluates it and ahead of its `canPlay` filter.
The collector's `PlayabilityVerdict` checks mana and additional costs without the AI's cost
preferences. It counts each targeting clause's candidates against the clause's minimum. It judges a
charm by how many of its offered modes have reachable targets. The random player filters its own
plays on the same verdict.

**Each candidate carries a fourth verdict bit, `timing`, and Forge's own answer is the label.** The
bit holds `canCastTiming`, computed by `PlayabilityVerdict` for a Forge AI player and the random player
alike. Recomputing the rule in Python from the snapshot would miss what Forge already applies:

- flash granted by a static, such as Leyline of Anticipation or Vedalken Orrery;
- a static that holds opponents to sorcery timing, such as Teferi, Time Raveler;
- a spell cast through another effect, which ignores its own timing.

Where Forge can name the static that decided the timing, its key goes in `responsible_static`, as
for the other verdicts. The keyword flags gain `split_second`. `can_play` becomes Forge's whole
answer, `canPlay` and `canCastTiming` together, and the verdict head gains a column for `timing`
beside it.

**Each candidate records which rules checks it fails, not only that it fails.** Beside `timing`, a
candidate carries `failed_checks`, a list naming each check Forge found unmet: split second, casting
speed, whose turn, phase or step, combat, activation limit, a script condition, the zone, a static
prohibition, and the cost. Each named check carries its `responsible_static` where a static decided
it. Forge groups most of these inside `SpellAbilityRestriction.canPlay`, so the hook calls the
parts separately where Forge exposes them, and the implementation has to confirm how finely it can
split them. The verdict head gains a column per check.

**Land plays are candidates too, and the land-play limit is a check of its own.** Playing a land is
a special action, not a spell, and gen-2's candidates leave it out. No record then shows rule 305:
whether a player may play another land this turn. Gen-3 lists every land a player could play beside
its spells and abilities, with the same verdict bits and checks. A land play past the limit fails a
check named `land_play_limit`, not `activation_limit`. The two limits count different things: an
activation limit counts one ability's activations, while rule 305.2 counts the turn's land plays
against a limit that statics raise. Mana abilities stay out of the candidates.

**The player slot reads how many land plays the turn allows.** The snapshot already counts the lands
a player played this turn. Gen-3 adds Forge's limit, `max_land_plays`, beside that count, so the
model compares the two directly. A static such as Exploration raises the limit, and so does a
floating effect such as Explore's "you may play an additional land this turn". The `affects` link
then runs from that line to the player whose limit it raises, as it runs from an anthem's line to the
creatures it pumps.

**A resolution records which branches of its chain ran.** Forge evaluates each chain segment's
`Condition$` as it resolves. The resolution payload gains `conditions_met`, one entry per segment
the chain conditions, saying whether the condition held, keyed by the segment index `attributed_to`
already uses. An outcome alone can be ambiguous, because a branch that ran may change nothing
visible on this board.

**The snapshot records whether each static line is in force.** Once the snapshot lists a permanent's
statics, each listed static carries `active`, Forge's answer to whether its condition holds now. A
permanent with different statics on its controller's turn then shows the text of both, which one is
in force, and, through the `continuous` records, what the one in force does.

**The board input says who controls, who owns, whose turn it is and who holds priority, for every
player and every card.**

| gen-3 input | slot | source |
|---|---|---|
| is the active player | each player | computed from the existing snapshot |
| holds priority | each player | computed from the existing snapshot |
| controller is the active player | each card | computed from the existing snapshot |
| controller holds priority | each card | computed from the existing snapshot |
| owner is the acting player | each card | new `owner` field per entity, at collection |
| owner differs from controller | each card | new `owner` field per entity, at collection |

The acting-player bits stay. Every row but the owner rows is an input-layout change computed from
what the snapshot already holds.

**Each condition is balanced between met and unmet in the curated corpus.** The fix has three parts:

- **Curation splits each condition's budget by its value.** Gen-2's curation already splits each
  class over rule families and then over outcome signatures, with one water-filling allocator, a
  reuse cap on short cells and the shortfall reported in the manifest. For a record whose acting
  line, candidate or listed static carries a turn or step condition, the signature gains whether the
  condition held, taken from `failed_checks`, `conditions_met` or the static's `active`. Met and
  unmet then draw equal budgets, a short side repeats up to the reuse cap, and the manifest names
  every condition that stays one-sided.
- **Collection evaluates both players' candidates at every priority stop.** A decision record is a
  rules-level question and takes no action, so the collector can ask it for the player without
  priority too. This needs the hook to evaluate candidates without priority correctly, because
  Forge's `canPlay` assumes the asking player could act; the implementation has to establish what
  Forge answers there.
- **Interventional forks fill the side that stays short.** A text whose resolution branch is seen
  on one turn only is a candidate for a fork that resolves it at a phase boundary of the other
  player's turn, under the existing fork rules and budgets.

**A knowledge probe measures each kind.** It takes records whose acting line, candidate or board
carries a turn or step condition and edits whose turn it is and the phase, then reads the prediction
the condition governs: the matching verdict column for a restriction, the predicted outcome or
branch for a resolution, and the affected creature's keywords or legality for a conditional static.
Further subsets cover casting speed under the same edits and a split-second spell on the stack.
Gen-2 has no such columns, so its baseline is `can_play` and its outcome predictions under the same
edits.

### Decision candidates are sampled twice, so a candidate that cannot be played from where it is costs almost nothing

**Gen-3 keeps a decision candidate in two draws: one before the rules check, and one after it at a
rate set by what the check found.** Enumerating both players' candidates at every priority stop
offers thousands of candidates per game. Most of them are cards that cannot be played from where
they are: a permanent's own cast, a graveyard card with no graveyard ability, the top card of a
library. Gen-2's single draw at `--playability-rate` keeps a tenth of them, so decision records
would outnumber every other kind many times over, and nearly all of them would repeat the same
`zone` answer.

**The first draw comes before evaluation, so a candidate it drops costs no rules check.** Each
enumerated candidate is kept with probability `--playability-rate`, whose default falls from 1 in 10
to 1 in 100. The flag keeps its name and its gen-2 meaning, the share of candidates evaluated; only
the default changes.

**The second draw keeps the common answers rarely and the unusual ones always.** Once a candidate is
evaluated, its failed checks, its zone and how it is played put it in one of three buckets. A
bucket's rate is the share of all enumerated candidates it keeps, both draws together, so the second
draw keeps a candidate with probability bucket rate divided by `--playability-rate`.

| bucket | what it holds | kept, of all enumerated |
|---|---|---|
| special | a candidate the rules treat unusually: forbidden by a static, played from outside its usual zone, through an alternative cost or a static's permission, or, in a zone it may be played from, failing any check but `cost` and `casting_speed` | every one the first draw keeps: 1 in 100 |
| zone | a candidate that cannot be played from where it is (`zone` fails), or an ability of another player's permanent failing only the activator check | `--zone-candidate-rate`, 1 in 10,000 |
| plain | a candidate in its usual zone failing nothing, or only `cost` or `casting_speed` | `--plain-candidate-rate`, 1 in 1,000 |

**The special bucket is where the rules the catalogue counts live.** A flashback from the
graveyard, a spell cast through Leyline of Anticipation's flash, an ability one Grand Abolisher
forbids, a second loyalty activation in a turn: each is a rule that decides playability in a way
the ordinary hand-and-battlefield case never shows. Keeping every one the first draw reaches gives
such a rule ten times the records a plain candidate gets, and a hundred times those of a candidate
failing only `zone`.

**Land plays fall in the same buckets, and a land in hand is a plain candidate.** A land is played
from the hand, and a land that is not there fails `zone`. A land's `whose_turn` failure is part of
its timing: rule 305.3 lets a player play a land only on their own turn, where a spell's
`whose_turn` is a restriction its own text adds. A land therefore counts `whose_turn` beside
`casting_speed`, and is special only for the reasons a spell is, the land-play limit among them.

**The random player still draws from every enumerated candidate.** Sampling decides which candidates
are written, not which the random player may play, so its plays and its records still agree on every
candidate they share.

**Writing one snapshot per priority stop, shared by its candidates, was rejected.** Every candidate
of one stop holds the same board, so storing it once would cut the bytes without dropping any
candidate. At these rates a stop rarely keeps more than one candidate, so sharing the snapshot would
save little, and it would end the rule that a record holds its own snapshot, which every reader of
the corpus relies on.

**A failed `zone` decides the bucket on its own, unless a static forbids the play.** A card that
cannot be played from where it is says nothing about the other checks it fails. A land on the
battlefield after the turn's land drop fails the land-play limit as well as `zone`, and every
permanent land does so at every later stop of that turn. Counting such a land as a land-play-limit
case would fill the special bucket with lands that were never playable. The same holds for an
ability of another player's permanent, which fails Forge's activator check (`script_restriction`)
at every stop because only its controller may activate it.

The per-check rule the collector applies, check by check:

- `zone`: the zone bucket, whatever else the candidate fails, unless it also fails
  `static_prohibition`.
- `cost`, `casting_speed`: bulk; the plain bucket when the candidate passes `zone`, the zone bucket
  when it fails it.
- `whose_turn`: bulk on a land play, special on a spell or ability.
- `script_restriction`: the zone bucket on a card another player controls, where it is the activator
  check; special otherwise.
- `static_prohibition`: special, with or without a failed `zone`.
- `split_second`, `phase`, `combat`, `activation_limit`, `land_play_limit`, `script_condition`:
  special when `zone` passes.
- A candidate that passes `zone` is also special when it is a spell or land play whose card is not
  in the hand, an activated ability whose card is not on the battlefield, an alternative cost, a play
  a may-play static permits, or a spell or land play that has flash only through a static while its
  player could not play it at sorcery speed.

### Legality is an output of its own, and the affected gate learns only what an action changed

**The affected gate answers whether an action changed an entity, and legality answers whether the
entity could be chosen.** The two come apart in both directions. Destroy all creatures affects every
creature on the board and targets none. Destroy target creature can target every creature that
hexproof, shroud or protection does not shield, and affects nothing until a target is picked. Gen-2 raises the gate on a
decision record's legal targets, so the gate learns legality on decision records and effects
everywhere else.

**`target_legal` is trained on every entity of a decision record, independently of the gate.** It
is 1 for each card or player in the candidate's `legal_targets` and 0 for every other entity in the
record. A decision record holds one candidate, so the label is defined for each entity. A candidate
with no targeting clause leaves the field unsupervised. The verdict computed from the rules alone
has to list every legal target, because every entity missing from the list becomes a negative.

**Playability records no longer train the gate.** A decision record observes no effect, so it says
nothing about whether an entity is affected. Setting the gate to 0 there would teach that Shock
affects nothing, against every Shock resolution record.

**Combat legality follows the same rule.** `attacker_legal` and `blocker_legal` train on their own
records, 1 for a legal creature and 0 for a forbidden one, and the gate is not raised. The
target-legality probe reads `target_legal` instead of the gate.

**A spell with several targeting clauses labels the union of their legal targets.** "Target
creature and target player" marks every legal creature and every legal player. The label cannot
say which clause an entity is legal for. Recording targets per clause would change the decision
payload, and gen-3 leaves it out.

**Dropping `target_legal` is not taken.** The gate already ranks legal targets above other
entities on decision records, but it would keep meaning two things depending on the record kind.

### A combat record's snapshot should be taken before the damage step deals any damage

**The snapshot is taken at the start of the damage step.** The damage-step probe forks already copy
the game at the phase event, before any damage, so the observed record can take its snapshot at the
same moment. The combat shape is read at the first damage event, as now, because no creature has
left combat by then. The assignment can be read at any point of the step, because Forge holds each
step's assignment as it was made.

### The keyword flags should say what a creature has protection from

**Gen-3 gives each protection its quality through its line.** [The keyword
decision](#a-keyword-with-a-forge-script-gets-its-own-e-and-keeps-its-flag-only-where-other-text-names-it)
gives protection a line from its fragment, and an instance's fragment names what it protects from.
Any quality then reaches the trunk as text, including ones no flag anticipates. The keyword file's
capture shows the template with the quality left blank, so the collector reads the instance's
fragment rather than the template. Protection also keeps its flag, since the engine may test it by
name. Fixed flags per colour, per card type and for everything remain the fallback if an instance's
fragment turns out not to carry the quality.

**The rare qualities need built examples, or the flags carry nothing the model learned.** Rule
702.16 says what protection does: damage from a source with the quality is prevented, and the
creature cannot be enchanted or equipped, blocked or targeted by such a source. Gen-3 draws the
examples from three sources, and per-rule rebalancing decides how many each quality gets:

- **Rule-labelled copies.** A copy of a real record grants a creature a protection quality and
  relabels the four outcomes by the rule, as the lethality copies relabel a death: the damage
  prevented, the block or target made illegal, the Aura put into the graveyard.
- **Altered-card scripts.** `collect-altered-cards` already swaps selectors from a whitelist. A
  protection keyword's quality is such a selector, so altered cards with another quality are played
  for real.
- **Interventional forks.** A fork grants protection mid-game and plays the turn out, so the
  outcomes come from Forge rather than from a rule written beside it.

Gen-2's evasion grid becomes the measure: its protection rows extend to the other qualities, from a
creature type to everything.

### A record holds an action and the whole state-based check that follows it

**State-based actions have no record of their own.** What a state-based check does is written into
the record of the action that left the board in that state. Shock deals 2 damage to a Grizzly
Bears, and the Bears' death is part of Shock's effect half. The same holds for a creature shrunk to
0 toughness, a token ceasing to exist, the loser of the legend rule and an Aura falling off. The
model then learns rule 704.5g as what Shock does to a creature with 2 toughness, which is the
question the effect model answers. Gen-2 already files most of these deaths this way. A combat
damage step's record holds its own deaths too, because it stays open until the step ends.

**The held effect half takes every death until Forge's state-based check is over, whatever reaches
the stack between its passes.** Gen-2 took the next action to mean that the check was over. A
dies-trigger put on the stack between two passes is such an action, and it comes before the check's
last pass ([Background](#collection-can-lose-or-misplace-events-without-leaving-a-trace)). Forge freezes the
game's view tracker for the whole check, every pass included. The collector already reads that
freeze to tell a state-based death from a cost paid for the next spell. In gen-3, a trigger that
reaches the stack while the tracker is frozen opens its own bracket without closing the held half.
Every death in the check's later passes joins the held half, and the half is written at the first
action after the check ends.

**The trigger keeps its own record.** Its bracket holds what it does when it resolves, and none of
the deaths of the check that put it on the stack. A death filed this way stays marked as no
clause's doing, as in gen-2, so a creature a destroy clause killed and a creature that died of
lethal damage stay distinct in the record.

**A state-based death with no held resolution and no open damage step still reaches no record.**
Such a death follows a change made outside any resolution, combat or land played. The count of
discarded events in the next subsection shows how often it happens.

### Collection counts what it drops, and gen-2's collector defects are closed before the first game

**Every discarded event is counted.** Gen-3 counts each event that arrives while no record is open,
by event type and engine phase, behind a debug flag, and runs a short pilot with the count on. The
count would have caught the first-strike loss on the first pilot.

**The defects that change what a record says are fixed before gen-3's first collection.** The nine
hook and collector defects the gen-2 record describes, the first-strike step, the withheld keyword
deleted instead of expanded, and the review's defects in the corpus build, targets and probes are
each fixed on master.

**Three smaller gaps are closed in the same pass:**

- **A probe fork's damage events carry their source**, recovered from the payload's
  `assignment_choices`.
- **Abilities reached through Flashback or a clone's copy are keyed.** The plays they record are
  ones the model should learn from. The variant keys under the card tree are looked into.
- **The random player stops looping on a free, repeatable ability**, and the snapshot's report of a
  set base under a boost is checked on more cards than the Gigantoplasm.

### The random player keeps gen-2's share of one match in four

**Gen-3 keeps gen-2's random-player share.** The rules gen-2's corpus shows rarely or with one
polarity only go to directed forks and to a coverage round of their scenarios' cards instead
([above](#a-directed-fork-needs-an-operation-and-a-trigger-on-the-live-board)). The paragraphs below
give the case for and against a larger share.

**Gen-3 could put a random player in far more matches than gen-2's one in four.** One option is a
random player in every match, acting at random at half its decisions. Gen-2's second pilot found that
a random player does not lengthen a game: its games ended on a median turn of 18, against 19 for games
between two Forge AIs. Its records hold the outcomes Forge's AI never chooses, such as Bolt aimed at
an 8/8 or a block the AI would not make. Every `can_play = false` in the corpus comes from it,
because the AI records only the candidates that already passed its own legality check.

**Five things count against a random player in every match.**

- **Random choices vary the outcome, not the rule.** Most rules the corpus lacks need a card or a
  board that self-play rarely deals: two legends, a Saga, a battle, an anthem beside a −1/−1
  effect. A random player changes what happens to the cards on the table and brings no new ones.
  Coverage decks and directed forks are what bring them.
- **Random-player boards are thinner.** In the second pilot they held 4.40 creatures per record,
  against 5.62 in games between two Forge AIs, because random attacks and blocks lose creatures.
  The rules that need crowded boards, such as layers, the legend rule and combats with several
  blockers, would grow rarer.
- **The Forge AI plays differently against a weak opponent.** It races and wins early, and enters
  fewer complex combats. In gen-2 that applied to a quarter of the corpus. In every match it applies
  to all of it.
- **The validation strata would have no games between two Forge AIs.** Nothing would then measure
  the model on the boards Forge's own play produces, the comparison gen-2's random-player slice is
  scored against.
- **Wasted records and the looping play grow with the share.** Random targets on a wide board
  mostly produce a resolution that changes nothing, which gen-2 accepted as a limit. The looping
  free activation has to be fixed first.

**The per-rule detectors decide the share.** Gen-2's records carry the random-player flag, so the
detectors run over gen-2's corpus can count each rule per game in random-player games and in games
between two Forge AIs. A rule found mostly in random-player games argues for a larger share, and one
found only in rich boards argues against. Whatever share is chosen, the validation strata keep
games between two Forge AIs.

**A softer random player stays outside gen-3.** Instead of drawing uniformly at half its decisions,
the random player would choose among the Forge AI's better options with some temperature. Its play would
stay plausible but differ from the AI's, without throwing creatures away. It depends on whether
Forge's AI exposes a ranking of its options, which has not been checked.

### Combat could get lethality copies of its own, as damage spells have in gen-2

**A combat copy would redraw the numbers of a qualifying block and label every death by the
rule.** It would set one creature's power and the other's toughness, label both creatures' deaths
and their damage taken by rules 510 and 702, and could grant a damage-step keyword with the step
marker set to match. The first-strike step makes 6% of combat records, and blocked fights are a
part of those. A keyword copy could show a first striker surviving its blocker as often as training
needs.

**Whether gen-3 adopts them depends on what the rest of gen-3 already fixes.** Three items above
change the same outcomes: the snapshot taken before the damage step, the block pairing in the input
and the whole first-strike step collected. Combat copies are worth their cost only for what remains after those. Three questions to
settle with them:

- Which blocks qualify: single blocks only, or several blockers once the pairing is in the input,
  with damage assignment order and trample.
- Whether rule labels or Forge's outcome is the target. Gen-2's spell copies chose the rule, and
  the rules index's comparison of scenarios with Forge settles it rule by rule.
- How many copies, and how they share an epoch with the field-weighted sampling.

The combat grid measures the result on blocks from the validation strata, which copies never touch.

## Result

**Gen-3's first training run, run 1, reaches a control score of 0.64.** It predicts the timing, cost
and target legality of an action almost perfectly, combat between two creatures well, and most
of the rules it is tested on better than chance. It does not learn evasion, blocking legality,
coloured mana or first strike.

**Run 1 reads a real card's line as English and an altered card's line as script, and the two
readings of the same line land near each other, not together.** So what the altered cards teach
reaches the real cards only through the kind of effect the two readings share.

**Run 1's control score was still rising slowly when its 100 epochs ended.** Its card-disjoint loss
rose from epoch 25, and its created-objects head predicted worse than a constant for 35 epochs. Gate
1 and the baselines were not measured.

**The collection pilot and the model's design hold up.** The first collection pilot passed every
check the run plan sets before the full collection. The model as built can learn three quarters of
the mechanical and legality rules, fewer than the plan expected. Collection keeps thirteen known
limits, each left in place on purpose. The epoch metrics a gen-3 run reports share their names with
gen-2's but not their records or definitions, so they do not compare with gen-2's figures.

### Run 1 reaches a control score of 0.64, still rising slowly when its 100 epochs ended

**Gen-3's first training run reached its best control score, 0.641, at epoch 96, and the score was
still rising slowly when the run stopped at epoch 100.** Run 1 (`2026-12-09-rule-mask-hard`) trained
the model as built, 256 wide, with the hard rule mask. Its data was the curated corpus of
2026-12-08, which holds 917,000 training records. It ran for three and a half days. Its patience was
35 epochs without a new best score, and that limit never ran out. Every figure below reads epoch 96,
the checkpoint run 1 keeps, unless it says otherwise.

The control score is the mean of four components, each scored on the selection half of a validation
stratum:

- the probes;
- the combat, damage and evasion grids;
- the rule tests;
- the explained deviance.

There are two validation strata. The card-disjoint stratum holds games whose cards training never
saw. The game-disjoint stratum holds games training never saw, played with cards it did see. Each
stratum's validation records are split in two halves. The selection half scores every epoch and
picks the checkpoint. The reporting half is scored only on the kept checkpoint.

![Four panels, one per control-score component (probes, grids, rule tests, explained deviance), each with one curve per validation stratum over run 1's 100 epochs](2026-10-30-effect-model-gen3/charts/control-components.png)

*Run 1's control-score components per epoch, on each validation stratum's selection half. Data:
`2026-10-30-effect-model-gen3/data/training-epochs.csv`.*

**The four components level off at different times.** The probes and the rule tests rise steeply for
about 15 epochs, then slowly. On card-disjoint games, the rule tests stop rising from about epoch
60. The grids climb almost in a straight line through all 100 epochs, and they are the component
still rising at the end. Explained deviance swings until about epoch 65 and then holds level. Most
of those swings come from the created-objects head
([below](#the-created-objects-head-predicted-worse-than-a-constant-for-35-epochs-before-it-learned)).

**The reporting halves confirm the selection halves' scores.** No checkpoint choice ever read the
reporting halves. Their control score is 0.642, against 0.641 on the selection halves.

| stratum (reporting half) | probes | grids | rule tests | explained deviance | stratum score |
|---|---:|---:|---:|---:|---:|
| card-disjoint | 0.891 | 0.406 | 0.751 | 0.498 | 0.636 |
| game-disjoint | 0.876 | 0.409 | 0.773 | 0.535 | 0.648 |

Data: `2026-10-30-effect-model-gen3/data/reporting-items.csv` (each item of the reporting halves,
with each stratum's four components and score).

### Run 1 predicts timing, cost and target legality almost perfectly, combat well, and evasion not at all

**On whether an action can be paid for, whether a trigger fires, whether a target is legal and how
long a P/T change lasts, run 1 is close to perfect.** It is weakest on whether a creature may block.
A probe asks a yes-or-no question about each validation record and scores the model's predicted
probability by its AUC, rescaled to `2·AUC − 1`. On that scale 0 is chance and 1 ranks every yes
above every no.

| probe (reporting half) | card-disjoint | game-disjoint |
|---|---:|---:|
| how long a P/T change lasts (until end of turn or not) | 0.988 | 0.988 |
| target legal | 0.965 | 0.976 |
| trigger fires | 0.957 | 0.950 |
| action affordable | 0.952 | 0.940 |
| creature dies | 0.845 | 0.862 |
| entity affected | 0.793 | 0.842 |
| creature may block | 0.736 | 0.729 |
| target legal under protection | (not scored) | 0.723 |

**The grids find combat between two creatures learnt, damage half learnt, and evasion not learnt at
all.** A grid edits one board along one axis, such as a creature's power, a damage amount or an
evasion keyword. At each edit it compares the model's reading with the outcome the rules give. The
score is `1 − error / baseline error`, where the baseline always reads the grid's mean outcome. On
that scale 0 is no better than the mean, and 1 is exact.

The two combat grids score about 0.8 on every keyword variant: one attacker against one blocker, or
against several. The damage grid scores 0.42 (card-disjoint) and 0.44 (game-disjoint). The evasion
grid scores just below 0 on both strata. The grid component weighs the three grids equally, so
evasion alone holds that component near 0.4.

**Gate 2 passes deathtouch, lifelink, trample and infect.** It refers first strike and double strike
to a probe, and it has too few records to judge indestructible and wither. Gate 2 adds a keyword to
a creature and checks whether the model's prediction moves the way the rules say it should. First
strike moves the right way about half the time, which is chance.

| keyword | records | moves the right way | verdict |
|---|---:|---:|---|
| infect | 647 | 0.995 | pass |
| trample | 612 | 0.992 | pass |
| deathtouch | 351 | 1.000 | pass |
| lifelink | 1,851 | 0.977 | pass |
| double strike | 487 | 0.613 | probe |
| first strike | 4,072 | 0.508 | probe |
| indestructible | 104 | (under-sampled) | probe |
| wither | 52 | (under-sampled) | probe |

**Run 1 knows when an ability may be played and whether its target is legal.** It does not know when
a static ability that holds only on a turn or in a step applies. It does not know what happens to
the creatures an anthem kept alive once the anthem is gone. The gen-3 knowledge probes edit real
validation records and score the model against the rule's answer on the edited board, by AUC (0.5 is
chance).

| probe | what it edits | card-disjoint | game-disjoint |
|---|---|---:|---:|
| casting speed | a sorcery-speed play, moved into or out of its own main phase with an empty stack | 1.000 | 1.000 |
| target legality | a target, made legal or illegal | 0.997 | 0.998 |
| timing restriction | whose turn it is or the step, for a play limited to one ("activate only during your turn") | 0.867 | 0.912 |
| split second | an object on the stack, given split second or stripped of it | 0.798 | 0.816 |
| anthem | the anthem destroyed; damaged creatures it kept alive should die (rule 704.5g, lethal damage) | 0.552 | 0.582 |
| static condition | whose turn it is or the step, for a static that holds only then ("during your turn, it gets +2/+2") | 0.502 | 0.499 |

Data: `2026-10-30-effect-model-gen3/data/gate2.csv` (gate 2 per keyword), `gen3-probes.csv` (the
gen-3 probes on both halves of both strata), `reporting-items.csv` (the probes and the grid
variants).

### The weakest outputs are blocking legality, coloured mana, land plays and zone changes

**Five outputs predict worse than a constant on both strata: blocking legality and four of the five
mana colours.** A handful of rule tests score close to chance. Explained deviance is the share of a
field's constant-prediction loss the model removes. On that scale 0 is no better than always
predicting the field's mean, and a negative value is worse.

| output (reporting half) | card-disjoint | game-disjoint |
|---|---:|---:|
| blocker legal | −0.51 | −0.46 |
| red mana produced | −0.19 | −0.14 |
| green mana produced | −0.18 | −0.25 |
| white mana produced | −0.16 | −0.22 |
| blue mana produced | −0.01 | −0.08 |
| minimum blockers | 0.02 | 0.02 |
| black mana produced | 0.06 | 0.03 |
| can be played (verdict) | 0.24 | 0.50 |
| +1/+1 counters | 0.26 | 0.22 |
| failed checks (verdict) | 0.28 | 0.40 |

The best-explained outputs are library events (0.96), attachment changes (0.94–0.97) and how long a
P/T change lasts (0.91–0.92), with the zone outcome close behind (0.88).

**The rule tests split into rules run 1 has learnt and a few it has not.** A rule test ranks the
model's reading on the records where a rule fires above its reading on the records where it does
not. Its score is the rescaled AUC. Of the 44 rules scored on card-disjoint games, 17 reach 0.9 and
6 fall below 0.5. Of the 53 scored on game-disjoint games, 22 reach 0.9 and 9 fall below 0.5.

| rule | mechanic | card-disjoint | game-disjoint |
|---|---|---:|---:|
| 305.2 | one land per turn, unless an effect allows more | −0.01 | −0.02 |
| 400.7 | an object changing zones becomes a new object | 0.29 | 0.44 |
| 107.5 | the tap symbol: a tapped permanent can't pay {T} | 0.39 | 0.46 |
| 121.2 | cards are drawn one at a time | 0.45 | 0.43 |
| 111.10a | the Treasure token | 0.49 | 0.58 |
| 510.2 | combat damage is dealt simultaneously | 0.51 | 0.52 |
| 205.2b | an object with several card types counts as each | 0.54 | 0.48 |
| 608.2b | a target illegal on resolution is not affected | 0.55 | 0.62 |
| 704.5f | a creature with toughness 0 or less dies | 0.58 | 0.92 |
| 704.5g | a creature with lethal damage dies | 0.59 | 0.55 |

Data: `2026-10-30-effect-model-gen3/data/reporting-items.csv` (every deviance item and rule test of
the reporting halves).

### Run 1 reads a real card's line and the same line as script to nearby vectors, not to the same one

**Run 1 encodes a real card's line read as English and the same line read as script to vectors that
agree on the kind of effect, but not on the line itself.** Run 1 reads a real card's line as its
prose. It reads an altered card's line as its script reading: the line's Forge script with its
free-text parameters dropped. The altered cards are meant to teach the model about the real cards
they were made from. That works best if both readings of a line land on the same `e`. The
surface-agreement probe encodes each of 38,433 distinct real lines both ways with the epoch-96
encoder and compares the two `e`.

The probe takes three measures:

- the cosine between the two readings of one line;
- the same cosine against the script reading of a random other line, and of a random other line with
  the same API type;
- the rank of the line's own script reading among all 38,433 script readings, ordered by nearness to
  its prose.

Every vector is centred on the mean prose `e` first, so a cosine of 0 means unrelated. The API type
is the Forge effect a line calls (`Draw`, `DealDamage`, `ChangeZone`).

| lines | pairs | cosine, own script reading | cosine, random line | cosine, same API type | median rank of own script reading | ranked first | ranked in the top 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 38,433 | 0.73 | 0.00 | 0.29 | 29 | 13% | 36% |
| card has an altered copy | 19,711 | 0.75 | 0.00 | 0.31 | 21 | 15% | 40% |
| card has none | 18,722 | 0.71 | 0.00 | 0.28 | 42 | 10% | 31% |

**The two readings of a line agree on the kind of effect.** For 92% of the lines with a same-API
partner, the line's own script reading is nearer its prose than another line of the same API type
is. Part of that agreement is trained: run 1's script-API head predicts the API type from `e` under
either reading.

**They do not agree on the line.** A line's own script reading is the nearest of all 38,433 for only
one line in eight. Some lines ranked above it are near-identical wordings, so the median rank of 29
overstates the distance. Even so, the amounts, targets and conditions that separate one line from
its neighbours land in different places under the two readings.

**Lines whose card has an altered copy agree a little more.** Training saw those cards' script
reading on the altered copy. Their median rank is half the rank of lines whose card has no copy.

**Agreement is weakest for cost reduction and mana abilities, and strongest for counterspells,
keywords and damage.**

| API type | lines | cosine, own script reading | median rank |
|---|---:|---:|---:|
| ReduceCost | 392 | 0.46 | 1,157 |
| Mana | 857 | 0.60 | 263 |
| Effect | 825 | 0.61 | 127 |
| ChangeZone | 3,873 | 0.66 | 77 |
| Continuous | 3,597 | 0.82 | 15 |
| DealDamage | 1,728 | 0.83 | 14 |
| Keyword | 2,002 | 0.85 | 8 |
| Counter | 398 | 0.87 | 17 |

Mana is also where explained deviance falls below a constant. The altered cards were built to give a
real card's line a contrast: the same board, a changed line, a changed outcome. Under run 1's two
readings, that contrast reaches the real card's prose only through the kind of effect the two share.

Data: `2026-10-30-effect-model-gen3/data/surface-agreement.csv` (the summary by group),
`surface-agreement-api.csv` (by API type); the per-line pairs are in the probe's report directory,
`output/effects/gen3/reports/2026-12-09-rule-mask-hard/kept-epoch/surface-agreement/`.

### The card-disjoint loss rises from epoch 25 while every score still climbs, the record heads' terms most of all

**From about epoch 25, run 1's card-disjoint validation loss rose slowly while its control score
kept rising.** The loss is the sum of terms over the outputs. Each term is an output field's loss
divided by the loss of a constant prediction. The sum splits into two parts:

- the per-entity fields, which make up most of it;
- the record heads: the verdict, the created objects, the global outputs and the value head.

![Three curves of run 1's card-disjoint validation loss per epoch: the total, the per-entity fields' terms and the record heads' terms](2026-10-30-effect-model-gen3/charts/card-disjoint-loss.png)

*Run 1's card-disjoint validation loss per epoch, split into the per-entity fields' terms and the
record heads' terms. Data: `2026-10-30-effect-model-gen3/data/training-epochs.csv`.*

**Most of the rise comes from the record heads.** The per-entity fields' terms rise a little until
about epoch 45, then hold level. The record heads' terms nearly double between epoch 45 and epoch
100. The training loss of every record head falls over the same epochs. Which head's validation loss
rises has not been measured.

Four per-entity fields still predict worse than a constant at epoch 100:

- bait counters (3.92 times the constant's loss);
- charge counters (1.92);
- blocker legality (1.59);
- taking the initiative (1.53).

The per-field losses per epoch are in `training-fields.csv`. The control score reads none of these
losses directly. Its deviance component reads only the fields whose constant-prediction loss lies
above the deviance floor.

Data: `2026-10-30-effect-model-gen3/data/training-epochs.csv` (each epoch's losses, gate F1, zone
accuracy, control components and deviance by head), `training-fields.csv` (each output field's
card-disjoint loss term per epoch).

### The created-objects head predicted worse than a constant for 35 epochs before it learned

**The created-objects head's explained deviance fell below 0 at epoch 6 and stayed there until about
epoch 41, apart from a brief rise around epoch 28.** It then climbed to about 0.7 by epoch 64, apart
from one dip at epoch 62, and held there. The head predicts the objects an action creates: whether
any are created, how many, and their kind, types and power and toughness.

![Run 1's created-objects head: mean explained deviance over its seven fields per epoch, one curve per validation stratum, with a line at 0 for a constant prediction](2026-10-30-effect-model-gen3/charts/created-objects-deviance.png)

*Run 1's created-objects head: mean explained deviance over its seven fields per epoch, on each
validation stratum's selection half. Data: `2026-10-30-effect-model-gen3/data/training-epochs.csv`.*

The head's training loss fell smoothly through the same epochs. So the head fitted the training
records while its predictions on validation games got worse than a constant. Which of its seven
fields stayed below 0 is not recorded per epoch, and the cause of the recovery is not known. At
epoch 96 every field of the head lies between 0.55 and 0.87 on the reporting halves.

### Run 1's `e` spreads over about thirteen directions and reads amounts worse than gen-2's

**Run 1's `e` spreads its variance over about thirteen equally weighted directions, slightly more
than gen-2's 256-wide checkpoints.** `e` is the vector the encoder computes for each ability line.
The measure here is the participation ratio, `(Σ variance)² / Σ variance²` over the principal
components. It counts how many equally weighted directions would give `e`'s spread of variance.

It is 12.8 over the 37,290 distinct texts of real cards and tokens. Gen-2's checkpoints sat between
9 and 12 ([gen-2
record](2026-09-18-effect-model-gen2-improvements-design.md#gen-2s-e-spreads-over-two-to-three-times-gen-1s-directions-and-a-linear-probe-reads-a-lines-kind-cost-and-amounts-from-it-far-better)).
The first principal component holds 15.5% of the variance. 16 components hold 90%, and 32 hold 99%.

**A linear probe reads a line's target type and mana cost from run 1's `e` better than from
gen-2's.** It reads most amounts worse, by most for life, counters and damage. A linear probe fits
one linear model per script fact on `e` and scores it out of fold. The folds group lines by card, so
no card's lines are both fitted and scored. The chart compares run 1 with gen-2's best 256-wide
checkpoint, B256. The two generations' texts differ in their conversion, so the comparison is close
but not exact.

![Paired dots per script fact, gen-2's B256 checkpoint and run 1's epoch 96, for the accuracy of the API type, line kind, mode and target type and the R² of the mana cost and seven amounts](2026-10-30-effect-model-gen3/charts/linear-probes.png)

*Linear probes of each unique ability text's script facts from `e`, gen-2's best 256-wide checkpoint
and run 1's epoch 96. Data: `2026-10-30-effect-model-gen3/data/embedding-probes.csv` and
`2026-09-18-effect-model-gen2/data/embedding_probes.csv`.*

The API type is a trained target in run 1. The script-API head reads it from `e` during training, so
the probe's 0.83 accuracy measures a trained readout, not something the encoder found on its own.
Grouping by API type in the UMAP projection and the nearest-neighbour lists has the same cause.

Data: `2026-10-30-effect-model-gen3/data/e-variance.csv` (the share of `e`'s variance per principal
component), `embedding-probes.csv` (every linear probe's out-of-fold score).

### The token table moved 13% over the run, and the relation tables grew from zero all run long

**By epoch 100, the median token row had moved 13% of its length away from epoch 3.** The token
table holds one input vector per vocabulary token, started at random. The table moved steadily, a
little more each epoch. 621 tokens never moved at all: tokens the vocabulary holds that no line run
1 read contains.

**The relation tables grew from zero through the whole run, and were still growing at epoch 100.**
When one slot attends to another slot it has a relation with ("attached to", "blocks", "triggered
by"), each attention layer adds a learnt vector for that relation type to the key and the value it
reads. These vectors start at zero.

The largest vectors belong to the relations combat and attachment rules turn on:

- must block;
- attached to;
- triggered by;
- linked by text;
- attacks.

At epoch 96, the must-block value vector is about half a slot value's length. The smallest vectors
belong to rare relations: bound to, mode of, goaded by. These stay at a tenth of a slot's length or
less.

The size of a vector says only that training moved it. Whether the model's predictions use the
relations is the relation-ablation probe's question, and that probe has not run.

| epoch | median token row moved | tokens never moved | relation key vectors, total size | relation value vectors, total size |
|---:|---:|---:|---:|---:|
| 8 | 1.1% | 626 | 7.5 | 8.2 |
| 19 | 2.7% | 623 | 12.3 | 13.3 |
| 40 | 5.5% | 621 | 18.0 | 19.5 |
| 60 | 8.1% | 621 | 22.1 | 23.9 |
| 80 | 10.6% | 621 | 25.5 | 27.5 |
| 100 | 13.0% | 621 | 28.3 | 30.5 |

Data: `2026-10-30-effect-model-gen3/data/checkpoint-tables.csv` (per kept checkpoint),
`relation-types.csv` (each relation type's key and value length against a slot's, at epoch 96).

### Run 1 leaves gate 1 and the baselines unmeasured

**Gate 1 did not run on run 1, and no baseline curve sits beside its scores.** Gate 1 compares the
model with an identity baseline. An identity baseline learns one vector per ability line instead of
reading the line's text, so it measures how much reading the text adds. No baseline was trained on
the 2026-12-08 corpus. Without one, the scores above have no floor to set them against, other than
the constant prediction that explained deviance uses.

### The first collection pilot passes every stage-3 check

**Every check the run plan sets on a collection pilot passes.** The run plan is the gen-3
quickstart (`specs/025-ability-effect-model-gen3/quickstart.md`), and its stage 3 is a short
collection whose records are checked before the full collection starts. The pilot is one
`sealed match-outcomes` run of 2026-12-06: six workers for twenty minutes, the default
decision-sampling rates, two interventional forks and two damage-step probes per game, and no
random player. Directed forks were aimed at one rule, 704.5f, the death of a creature with toughness
0 or less, at probability 1. A directed fork is a copy of the live game with one edit made to its
board, played on so that a rule is recorded on the side self-play leaves short.

| check | result |
|---|---|
| every record carries `generation: 3` | 173,358 of 173,358 |
| every new record field varies, or is constant for a reason | all but the constant fields listed below vary |
| the dropped-event table is printed, with the `mana_produced` events that name no mana | printed; 0 of 5,396 name no mana |
| no trigger record holds a death of the state-based check its trigger arrived in | none, by either test below |
| every directed-fork record carries `aimed_at`, `directed` and `fork = true` | all 190 do, and no other record carries `directed` |

**A pilot game writes 371 KB of gzipped shards, and six workers play about 2,650 games an hour.**
At that size and speed, the 100,000 games of the full collection take about 37 GB and a day and a
half. The pilot had no random player. The full collection gives a random player to a quarter of
its matches, and its boards are thinner, so its games may run smaller and faster than the pilot's.

| pilot, 2026-12-06, six workers | value |
|---|---:|
| games (with a game-end marker) | 883 (878) |
| hours, first to last record | 0.33 |
| games per hour | 2,653 |
| gzipped shard bytes per game | 371 KB |
| JSON bytes per game | 7.4 MB |
| records per game | 196 |
| decision records per game | 10.9 |
| directed-fork records | 190 |

Data: `2026-10-30-effect-model-gen3/data/pilots.csv`.

#### No trigger record holds a death of the check its trigger arrived in

**The deaths of a state-based check stay in the record of the resolution before it.** A
resolution's effect half is held open across the state-based check that follows it and takes every
death that check causes. A trigger that fires during the check, such as a dies trigger, gets a
record of its own, and that record must hold none of those deaths. A death the trigger's own
resolution causes later is the trigger's.

**Two tests over the pilot's live games find no trigger record holding such a death.**
- No triggered ability's effect half holds, as no clause's doing, the death of the permanent whose
  death fired that same trigger.
- No permanent's death is filed in two effect halves, one of them a trigger's, without the
  permanent returning to the battlefield between the two. A permanent that dies, returns and dies
  again is two deaths. Spined Thopter, sacrificed on turn 10, returned on turn 19 and killed by Pith
  Driller's −1/−1 counter on turn 20, is one such permanent, and its second death is in Pith
  Driller's record.

#### The fields that stay constant are fixed by the run's flags, fixed by the record's construction, or rare

**Each record field the pilot never varied has a reason, and none is a field the writer fails to fill.**
`field-coverage` lists every record field whose value never changed over a corpus. A field the
writer fills with a fixed value reads the same as one it never fills, so each constant field needs
a reason.
- Fixed by the run's flags: the run id, the worker mode (every worker ran on the patched engine),
  the random-player flag (the pilot had none), and the directed fork's variant and operation (one
  rule with one variant).
- Fixed by how the record is built: a cost half's events are always the cast card's move to the
  stack, attributed to no clause. A turn action's events are attributed to no clause. A trigger's
  firing event, the pending event and a rewrite's incoming and outgoing events are the event as it
  arrived, so they carry no duration and no clause. A draw, mill or discard writes one event per
  card, so its count is 1. Each event type's trigger mode is one name.
- Rare in 878 games: rad counters and unlimited land plays (both known limits below), emblems, a
  continuous effect that changes a name, an attacker that must attack another defender, a rewrite
  of an unknown event, a destruction that cannot be regenerated, dice, piles, extra phases, and a
  speed change other than +1.

**Eleven of the record members fixed by the record's construction are reported as `const` rather
than `fixed`.** `field-coverage` tags a member `fixed` only when the table of gen-3 record members
(`src/effects/domain/gen3_members.py`) says the writer fixes it, and those eleven are not marked
there. Event parameters have no `fixed` tag at all. Each pilot therefore lists them again.

#### The dropped events are the ones no record is meant to hold

**Nearly all dropped events happen while no record is open by design.** The largest are the draws,
shuffles and moves before the first turn, land plays, attackers tapping as they are declared, and
the cleanup step ending "until end of turn" effects. No `mana_produced` event was written without
the mana it made.

### Gen-3's model as built can learn three quarters of the rules, short of what the plan expected

**The rules map, rerun against the gen-3 model as built, finds 1,275 of the 1,647 mechanical and
legality rules learnable.** The map against gen-2's model found 505, and the plan expected 1,570
([Description](#33-new-inputs-and-22-new-outputs-would-make-all-but-77-rules-learnable)). Each of
the 372 rules still out of reach names what it lacks, and those gaps fall into three groups. The
largest are gen-3 fields built narrower than the rules need: a library card below the top gets no
slot, so no output sees it move, and the history of the turn and game holds only a few counts. A
rule can fall in more than one group.

| what keeps a rule from being learnable | gaps named | rules |
|---|---:|---:|
| a gen-3 field built narrower than the rule needs | 51 | 182 |
| a gap the plan did not foresee, left to a later generation: a choice made on resolution read only as a count, a card's back face, the values a copy took | 115 | 174 |
| left out on purpose: the game's end, subgames, casual mechanics, engine procedure | 45 | 95 |

A second reading of every rule logged 356 disagreements and open questions, each settled against
the code. Fourteen pointed at faults outside the map's own lines: in `rules/MODEL-FIELDS.md`, the
reference the map reads, in the scenarios and the triage, and in the event the rules ending the game
named. All are corrected.

Data: `2026-10-30-effect-model-gen3/data/heads-gaps.csv` (every gap with the rules it keeps out of
reach), `heads-verdicts.csv` (the verdict counts) and `heads-findings.csv` (every finding of the
second reading with its settlement).

### Gen-3's epoch metrics share gen-2's names but measure other records under other definitions

**No number a gen-3 training run reports can be set beside gen-2's.** Two comparisons between the
generations hold elsewhere: the rules map above compares what each model can learn, not how well it
learns it, and the linear probes of `e` compare what each encoder's vector holds. Two things separate the epoch metrics: the records they are computed on, and how
each is computed.

**Gen-3 validates on a corpus that holds other boards.** Gen-3's corpus is collected from scratch
under a new record schema and balanced rule by rule
([Description](#gen-3-indexes-its-corpus-by-the-rules-of-the-game)). Its validation records hold
the boards that each rule's share of the corpus draws in. Gen-2's held the boards its self-play
produced most often. A metric computed the same way in both generations still reads a different mix
of easy and hard boards.

**Every epoch metric gen-2 reported changed its definition in gen-3.** The table gives the range
gen-2's best checkpoints reached and what gen-3 changes in each metric.

| metric | gen-2's best checkpoints | what gen-3 changes |
|---|---|---|
| affected gate F1 | 0.807–0.827 | The gate learns only whether an action changed an entity. Gen-2 also raised it on a decision record's legal targets, which gen-3 trains as a legality output of its own ([Description](#legality-is-an-output-of-its-own-and-the-affected-gate-learns-only-what-an-action-changed)). |
| zone-outcome accuracy | 0.958–0.974 | Gen-2 counted the share of affected entities whose zone the model predicted. Most affected entities stay where they are, so a model that always answers "stayed" scores the share of them that stayed. Gen-3 takes the accuracy of each zone outcome seen at least 10 times and averages them with equal weight, so always answering "stayed" scores about one over the number of outcomes. The zone outcome also gains the destinations gen-2 merged. |
| explained deviance | 0.018–0.028 | Gen-3 averages it over the amount fields whose constant-prediction loss is above the deviance floor ([Description](#the-deviance-floor-is-004-nats-where-gen-2s-output-fields-turn-noisy)), and scores amounts by a negative binomial where gen-2 used a Poisson. |
| card-disjoint and game-disjoint validation loss | 3.51–3.93 and 2.83–3.18 | Gen-2 summed 47 output-field terms. Gen-3 sums more than 300 terms over its new outputs, each divided by its constant prediction's loss ([Description](#the-training-loss-puts-every-output-field-on-one-scale-with-amount-distributions-that-fit)). |
| control score | none | Gen-3's stopping and checkpoint choice read it; gen-2 had no counterpart. |

The affected gate's F1 scores its yes-or-no answer to whether an entity was affected, weighing
missed entities and false alarms together. Explained deviance is the share of a field's
constant-prediction loss the model removes: 0 is no better than always predicting the field's mean,
and negative is worse.

A direct comparison would need both models scored on one set of boards, over the outputs both
have: the affected gate, the zone outcome and the amounts. Gen-3's evaluation and probes refuse a
checkpoint with another input layout, so no such comparison exists.

Data: `2026-09-18-effect-model-gen2/data/checkpoints.csv` (gen-2's checkpoints, rows with role
`best`).

### Collection keeps thirteen known limits, in mana counting, fork speed, games that crawl, two constant fields, one kind of cast, a sacrifice Forge's AI leaves unpaid, a trigger with no legal target, an ability two saga chapters grant, two rules the records cannot count, the rules without a detector and the rules no directed fork can record

**Thirteen limits of collection were found and left in place.**
- The untapped mana production counts a mana ability with a mana cost of its own, such as a filter
  land's, without checking that its {1} can be paid.
- The affordability check that decides whether a decision candidate's mana cost can be paid counts
  no such ability. It also lets each card make one activation's mana, which slightly undercounts a
  card with several mana abilities that need no tap.
- Two stock Forge mechanics make forks slower without changing what they record. A static with
  `IgnoreEffectCost`, such as Lost in Thought's, adds a command on every static check, and
  Reconfigure adds a leaves-play command each time it attaches.
- The corpus holds no game that crawls to its end. On a board of several dozen permanents,
  Forge's AI takes seconds for each decision, and the game lasts many minutes. About one game
  in 400 runs past five minutes. The supervisor kills its
  longest-running worker once a minute, so a worker lives about one minute for each worker in
  the pool, and that kill is what ends a crawling game. A game cut this way writes no game-end
  marker, and `build-corpus` drops it whole. Games that reach a very large board are therefore
  rarer in the corpus than in self-play.
- `field-coverage` finds two snapshot fields constant on the pilot. A player's rad counters
  come only from Fallout cards, which sealed pools do not hold, and unlimited land plays are rare.
  Both are checked again after the coverage round.
- A spell that may be cast at instant speed for an extra cost is listed as one decision candidate,
  at its printed timing. Rout can be cast as though it had flash for {2} more. At instant speed
  its candidate fails the timing check, although the cast with the extra cost is legal. The
  records never show that cast as a legal play.
- A spell Forge's AI casts can resolve with its sacrifice cost unpaid. The AI decides which
  permanent a cost sacrifices before it pays the mana, and its mana payment can then sacrifice
  that same permanent, a Treasure or an Eldrazi Spawn, for mana. The sacrifice part reports itself
  paid all the same. It happens in ordinary games of the AI against itself. Forge's payment code
  is left as it is.
- An ability that two chapters of a saga grant to a permanent reaches the model with no text. Song
  of Freyalise's chapters I and II both give creatures "{T}: Add one mana of any color." Forge
  builds the granted ability with no link back to the chapter that granted it. A record of it
  therefore keys the saga's chapter keyword without naming a chapter, and that key matches all
  three chapter lines. Such keys are rare.
- A mandatory triggered ability with no legal target can resolve and fizzle. Rule 603.3d removes
  such a trigger from the stack when it is put there, so it never resolves. Forge's AI puts it on
  the stack with no target instead, and it fizzles on resolution. Its record is a resolution
  whose outcome is fizzled, with no target and no event, where the rules would leave no record.
  The board ends the same either way. Cloudspire Skycycle returning to the battlefield with no
  other creature or Vehicle to target is one such record, and they are rare. Forge's trigger
  handling is left as it is.
- About 150 rule scenarios have no detector although a record field holds what decides them. A
  detector is the declaration that says which records show a rule firing and which show it not
  firing. For these scenarios no detector parameter reads the field. `rule-counts` therefore
  reports no examples for their rules, and neither a rule test nor a directed fork can be aimed at
  them. The largest groups need a condition on a decision candidate, such as why a target or a
  cost is illegal, a parameter of an event, a qualifier on a trigger, or the kind of replacement
  that applied. Each scenario states what is missing in its declaration, in a reason that starts
  with "Could not express".
- A permanent exiled by its finality counter is recorded without the name of what exiled it. A
  finality counter reads "if this permanent would be put into a graveyard from the battlefield,
  exile it instead" (rule 122.1h). Cards that return a creature from a graveyard for one more use
  put it on that creature. When a replacement effect changes an event, collection writes a rewrite
  record, and that record names the replacing effect by the card and the script line it is
  printed on. A finality counter's replacement is printed on no card: Forge builds it while the
  game runs, from the counter. The rewrite record of such a death therefore names no ability and
  no line. The counter on the permanent, in the record's snapshot, is the only sign of what
  exiled it, and no detector parameter reads a counter to tell which replacement applied. Rule
  122.1h therefore has no detector. `rule-counts` reports no examples for it, and it is not on
  the list of rules that directed forks are aimed at. A directed fork is a copy of a game with
  one edit made to its board, played on so that a rule is recorded both firing and not firing.
  The records of such a death still hold the counter and the exile.
- Two parts of rule 601.2c, which governs how targets are chosen as a spell is cast, cannot be
  counted. The first part lets one object be chosen once for each instance of the word "target".
  Spiteful Blow reads "destroy target creature and target land", and Dryad Arbor, a land that is
  also a creature, can be named for both. The second part makes a player obey an effect that says
  a certain permanent must be targeted. Standard Bearer forces an opponent's spell to target it
  if able. Both parts are decided while the targets are chosen. Collection records that moment
  as a decision record, which lists the objects each candidate play may legally target. The list
  is one set for the whole spell, the union over its targeting clauses, and it holds no chosen
  target. It therefore cannot show one object chosen for two clauses. Forge checks Standard
  Bearer's requirement against the targets once they are chosen and does not narrow the list, so
  the list shows a Grizzly Bears beside Standard Bearer as a legal target. The scenarios of both
  parts have no detector. A third part of the rule, that one instance of "target" cannot name
  the same object twice, has one.
- Twenty-two rules have no directed fork of their own. For twenty-one of them, no single change
  to a board makes a game record the polarity of the rule that self-play leaves short. They are left
  off the list of rules directed forks are aimed at, each with its reason in `NOT_DIRECTED`
  (`scripts/rules_catalogue.py`), and their scenarios keep their detectors. They fall into four
  groups. The twenty-second, 702.19e, needs no fork of its own. Its short polarity is an attacker
  with trample over planeswalkers whose planeswalker has left combat. The fork aimed at 702.19f
  records that polarity: it puts Thrasta, Tempest's Roar, which has the keyword, in the place of such
  an attacker without it.
  - The short polarity of six rules is an event that a replacement effect meets without changing
    it, or a game restart. Forge reports a replacement to the collector only when it changes the
    event, so no board makes it write the record that Rest in Peace (400.6), Lich's Mirror
    (704.7) or madness (702.35a) met an event and left it alone. The same holds for a creature
    sacrificed as a cost whose move a replacement meets and leaves alone (118.11). A board with
    Rest in Peace added records only the replaced sacrifice, which self-play already records
    more than twenty thousand times. A stun counter's replacement changes every untap it meets,
    so no board shows it leaving one alone (122.1d). A restart (104.6, Karn Liberated's ultimate)
    is refused in every fork, because it resets a counter the live game's triggers take their ids
    from.
  - The short polarity of five rules is out of reach of any edit. Four need a play made in response
    or a sequence of plays: a battle's defeat trigger countered (704.5v), a spell copied for each
    target while another is on the stack (707.10d), a craft that finds its card gone (702.167a),
    and a face-down merged permanent built in four casts (730.2g). The short polarity of 111.10n no
    game shows at all, because a Sorcerer Role always gives its +1/+1.
  - Four rules have no scenario variant whose fork the detector can read on the short polarity.
    701.12h has only scenario variants the catalogue marks as making no contrast. Replacing Beloved Beggar with a card
    without disturb leaves no disturb candidate to record (712.11d). The detector of 701.24g
    counts no near miss at all. A meld fails when one of its two permanents is a token (701.42b),
    and no edit makes a token: an edit puts cards on the battlefield, so its one scenario variant makes
    the meld that self-play already records.
  - Six rules turn on a fact the records do not hold. Forge casts a cascaded card as a cast of
    its own, after the cascade trigger has resolved, so the trigger's record cannot say whether
    the cascade found a card (702.85a). A fused split card's cast is keyed on its first half's
    line, so its affordability cannot be told from that half's (702.102c). Enlist is an optional
    attack cost whose trigger exists only once it is paid, so no record shows an enlist that
    tapped nothing (702.154a). No record names the static that forbids a suspend (702.62c) or
    makes a life payment impossible (119.8). No Forge card prints poisonous. Virulent Sliver and
    Snake Cult Initiation grant it through a static, so a poisonous trigger's record names the
    static's line. The detector of 702.70b looks for the keyword's own line and tags that record
    with neither polarity. A fork that gives Grizzly Bears poisonous and makes it attack does poison the
    defending player, and its records are tagged with neither polarity either.

## Future plans

**Run 2 reads every card as script, starts its input vectors small and is measured against a
baseline. The catalogue and collection items below it stay open.**

- **Read every card's lines as script in run 2**, real cards as well as altered ones, so an altered
  copy's contrast applies to the line it was made from.
- **Start the token, position, role and number vectors small, with a learning rate to match.**
  The number vectors start far smaller than the token vectors beside them. That gap is one
  candidate cause of the amounts the linear probes read worse than gen-2's.
- **Train an identity baseline**, so that gate 1 runs and run 2's scores have a floor.
- **Measure what the relation tables do**, by scoring a checkpoint with them zeroed, whole and one
  family at a time, and by scenarios built on relations: an anthem destroyed, a creature that
  can't block, hexproof, protection, a forced block, a control change.
- **Find which record head drives the card-disjoint loss's rise, and which created-objects fields
  stayed below a constant**, by scoring both per field and per epoch.
- **Make evasion, blocking legality, coloured mana and first strike learnable**, starting from
  what the grids, gate 2 and explained deviance name.

- **Rerun the map against master's targets**, then make the input and output changes in the order
  the Description sets, rerunning the map after each to count what it made learnable.
- **Run the per-rule detectors over gen-2's corpus.** The counts, split by random-player games, games
  between two Forge AIs and aimed records, say which rules self-play covers,
  which need directed forks, and how large a share of matches the random player should get.
- **Classify the scenario variants' changes into fork operations**, build all ten operations and
  a board precondition for each rule enabled for directed forks, and leave puzzle-style setups for
  the rules that remain.
- **Compare the scenarios with Forge**, starting with the ten suspected Forge departures in
  `rules/FINDINGS.md`.
- **Build the collection items not yet in**: every line of a permanent, the timing bit and failed
  checks, the owner field, the combat snapshot at the start of the damage step, the entities each
  static affects, permanent-spell resolutions, turn-based action records kept out of the corpus,
  anchored attackers records carrying the attack tap, and the dropped-event count.
- **Give the detectors the parameters the scenarios without a detector need, and list a cast at
  instant speed for an extra cost as a candidate of its own**, in a later generation. Both are
  limits collection keeps for now.
- **Name a replacement that no card prints on its rewrite record, and record the targets chosen
  for each targeting clause of a cast**, in a later generation. The first makes the finality
  counter's rule countable, the second the two uncounted parts of rule 601.2c.
- **Write a new scenario variant for each rule left without a directed fork**, where a board edit
  or a forced play can make its short polarity: a disturb card one land short of its cost for 712.11d. The
  rules whose fact the records do not hold need that record field first, and 702.70b needs a
  poisonous trigger's record to name the keyword it comes from.
- **Draw more of the records a weak output field needs, in gen-4** ([gen-4 record](XXXX-XX-XX-effect-model-gen4-design.md)),
  starting from the fields gen-3's model leaves weak.
