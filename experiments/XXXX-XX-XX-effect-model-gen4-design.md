# Ability effect model — gen-4 (draft)

## TL;DR

Some of the effect model's output fields stay weak while the others improve, and training cannot
respond: each record's share of training is fixed when the corpus is built. Gen-4 plans training
that draws more of the records a weak field needs, from the whole corpus, with the mechanism and the
controller still to choose. It also takes up what gen-3 leaves to a later generation: the model sees
both players' hidden information, no output says which library cards a player knows, three outcome
fields learn only from the times they happened, checkpoint selection does not see how far a keyword
moves a prediction, an effect half cannot see the mana its source was cast with, an ability Forge
builds anew on a copy reaches the model with no text, Forge's AI can pay a sacrifice cost with the
permanent it spent on mana, an ability two saga chapters grant reaches the model with no text,
keyword reminder text comes from a hand-written copy of Forge's formatting, and an outcome that a
player's choice during the resolution decides records the choice of Forge's AI along with the rules. It also plans to score each member of the wide subtype and keyword output lists against
the vector the model's input reads that member by, as language models score each token against its
own input vector.
Before any of that, gen-4 decides whether to undo a connector refactor that stops every collection
against gen-3's converted cards, or to convert the cards again and start a new corpus.
Nothing has run.

## Background

Gen-4 is the fourth generation of the ability effect model. It follows gen-3, described in
[`2026-10-30-effect-model-gen3-design.md`](2026-10-30-effect-model-gen3-design.md) and called the
gen-3 record below. Gen-3 rebalances its training by rule of the game when its corpus is built, and
leaves training that reacts to a weak field to gen-4.

### The connector no longer matches the cards gen-3 converted, so no collection can run

**Every collection now refuses gen-3's converted cards, because the connector's key code changed
after they were converted.** The key code is a hash over the compiled connector classes that decide
the keys a record names a card's lines by: `connector_digest` in
`src/price_predictor/infrastructure/converted_provenance.py` computes it over the classes its
`_KEY_CODE` pattern matches. A conversion records the key code of the connector that made it. A
collection compares that with the key code of the connector it runs, and refuses the conversion when
the two differ.

**A code-health refactor changed one of those classes without changing what it produces.** Commit
`80e0fab18` removed `CardFace`'s eight-argument constructor, which did nothing but call the full
constructor with no colours. `FaceParser`, one of the key-code classes, now calls the full
constructor with no colours itself. The cards it builds are the same, but its compiled class is not,
so the key code moved from `6fd27a98c35f` to `cd5663d288d8`. The gen-3 converted trees under
`output/effects/gen3/converted/` record `6fd27a98c35f`.

**Converting the cards again lets collection run, but only into a new corpus.** A records directory
refuses a collection, and `build-corpus` refuses its records, when the conversion it already holds
has another key code than the new one. Records from a new conversion therefore cannot join gen-3's
records directories. Until the cards are converted again or the refactor is undone, the integration
tests that collect against the gen-3 converted trees fail: `test_collect_coverage_stop.py` and
`test_worker_recycle.py` under `tests/integration/effects/`.

### Some output fields stay weak while the others improve

**A few fields with a real amount to learn barely moved between the first two epochs that scored
them.** Each output field is scored by its explained deviance: the share of the loss of the best
constant prediction that the model removes, where 0% is no better than always guessing the field's
average. The table reads gen-2's first arm, which predicts 46 output fields per entity
([gen-3 record](2026-10-30-effect-model-gen3-design.md#some-output-fields-stay-weak-while-the-others-improve)).

| field | loss of the constant prediction | epoch 3 | epoch 4 |
|---|---:|---:|---:|
| `keywords_gained` | 0.565 | 21% | 21% |
| `poison_delta` | 0.138 | −11% | −14% |
| `life_delta`, for comparison | 2.402 | 80% | 81% |

**Training cannot respond to a weak field.** Each record's share of training is fixed when
`build-corpus` writes the dataset, and the trainer only shuffles within the one shard it holds.

**Which fields are weak after gen-3 is not known until gen-3 trains.** Gen-3 adds outputs, reads
every line of a permanent, ties each line to its card, rebalances by rule and puts every field on
one scale in the loss. Gen-4 starts from gen-3's per-field scores rather than gen-2's.

### Each subtype and keyword an output can name is learned on its own, apart from what the input knows of it

**The model learns each of the 565 subtypes and 203 keywords its outputs can name as a separate
yes-or-no answer with weights of its own.** Four per-entity outputs carry these lists:
`subtypes_gained`, `subtypes_lost`, `keywords_gained` and `keywords_lost`. Each of the four groups
of created objects carries them too. A subtype is gained or lost far more rarely than damage is
dealt, so most members of these lists appear in only a handful of training records, and their
weights learn from those records alone.

**The input already holds a learned description of each member, and the outputs never use it.** A
card slot reads its subtypes through a table of one learned vector per subtype. A keyword reaches
the model as a line of text, read through its reminder text, with its own ability vector `e`, the
fixed-width vector the text encoder makes of a line. When
the model learns that Goblin and Kobold behave alike, that knowledge sits in the input table and
does not reach the output column that predicts a creature becoming a Goblin.

### The model sees both players' hidden information, though it is meant to play as one player

**Gen-3's input shows the model every card a player could not see.** Collection is omniscient by
design: a record holds both hands, the real face of every face-down card and the order of each
library. Gen-3's reader puts all of it in the input. It gives both hands' cards a slot each, and it
reads a face-down card's real face and the ability lines printed on it whoever controls the card. A model meant
to advise one player therefore learns from information that player never has.

### Where a player chooses during the resolution, the outcome records the choice of Forge's AI as well as the rules

**A record's outcome follows from the rules and its board only when nobody chooses anything while
the ability resolves.** Collection writes a resolution as two records: the cost half holds what
was paid, and the effect half holds what the resolution did. The effect half's board is read when
the resolution starts. By then every
response has resolved and the targets are fixed. A choice made during the resolution comes after
that board. Such choices include the creature a player gives up to "target opponent sacrifices a
creature", the card a player discards when that player picks it, the card a search finds, and
whether a "you may" is taken. Forge's AI makes these choices even for gen-3's random player, a player that
draws its plays at random among the legal ones: the random player answers only a mandatory choice
that the AI leaves unanswered.

**On those records the outputs learn the choice of Forge's AI along with the rule.** An edict's zone
outcome teaches which creature Forge's AI gives up, not only that one creature goes to the
graveyard. However well the model knows the rules, it cannot be certain on such a record, and its
probabilities there describe the AI's habits. The zone outcome is the output most exposed, because
edicts, discards and searches all move cards between zones. Gen-3's collector does not record which
player chose what, so the share of records a choice decides is not measured.

**Seeing the board as one player makes these records harder still.** A choice the other player makes
then often turns on cards the model no longer sees, such as the card that player picks to discard
from a hand the model sees only as a count.

### No output says how many cards from the top of a library a player knows

**After a scry, a look or a reveal, a player knows the top cards of a library, and gen-3 neither
records nor predicts it.** Gen-3's collector records what happens to cards, not what each player
knows about them. No output field can therefore say how many cards from the top of a library a
player has seen.

### Three outcome fields learn only from the times they happened

**`door_unlocked`, `entered_in_combat` and `became_blocked` take no value when no event names them,
so the model sees them only where they are 1.** An output field takes a silent value, 0 when no
event names it, only where the collector writes its event for every occurrence. Gen-3's records miss
some occurrences of these three:
- A Room spell's entry unlocks the half that was cast and writes no `door_unlocked`.
- Forge puts a creature into combat through `Dig`, `DigUntil`, `Meld`, `ChangeCombatants`, `Block`
  or a sneak cast, and writes no `entered_attacking` or `entered_blocking`.
- An attacker blocked by a creature put onto the battlefield blocking, or through `SwitchBlock` or
  `Camouflage`, gets no `became_blocked`.

A silent 0 on these fields would teach the model that the outcome did not happen in records where it
did. The collector fix is planned for the end of gen-3's implementation, but the gen-3 records
collected before it keep the gaps.

### Checkpoint selection never sees how far a keyword moves a prediction

**Gen-3 measures how far each damage-step keyword moves a prediction, and only reports it.** Gen-3's
gate 2 reads each real combat of the game-disjoint games twice, once as it happened and once with
one keyword removed from one creature, and counts how often the prediction moves the way the
keyword's rule says. Beside that count, gen-3 reports the share of the right move the model
makes. The right move comes from the record's own events: removing lifelink from a creature that
dealt 2 damage should lower its controller's predicted life gain by 2. The share is a report line
and changes no verdict.

**The control score, which picks the checkpoint, does not read the share.** A checkpoint whose
model moves the right way by a fraction of the right amount is chosen as readily as one that
makes the whole move.

### An effect half cannot see the mana its source was cast with

**Gen-3's effect half reads none of what its acting source paid, so an effect that depends on the
mana spent cannot be learned from it.** Converge counts the colours spent (Prismatic Ending exiles a
permanent whose mana value is at most that count), adamant checks for three mana of one colour, and
some triggers check whether mana of a kind was spent. Each reads the payment of the spell or
permanent whose ability resolves.

**The payment is hidden because a forced resolution's source paid nothing.** Collection forces some
resolutions in a copy of the game, without their cost being paid, to see what they do. On the
2026-11-23 pilot, the acting source shows zero mana spent on 73% of forced effect halves and on 0.7%
of live ones. Shown, the payment would let the model tell forced records from live ones and learn
from that instead of from the card.

### An ability Forge builds anew on a copy reaches the model with no text

**When a permanent becomes a copy, Forge builds some of the copied abilities anew instead of copying
the original's, and gen-3 gives each such line no text.** Each ability line in a record carries a
key into the converted card files, such as `forest.txt spell 0`, and the model reads the line's text
from that file. Vesuva entering as a copy of a Forest gets the Forest's mana ability built on the
copy. A copied planeswalker gets the replacement that makes it enter with loyalty counters built the
same way. The connector's key resolver finds neither among the lines the original card prints, so it
marks the line runtime-only, and the model reads a line with no text.

**The gap is small.** The gen-3 pilots' checks find between about one in ten thousand and one in a
thousand board lines runtime-only. The pilots' count also holds lines runtime-only for other
reasons, such as the Mountain mana ability Blood Moon grants a land.

### Forge's AI can pay a sacrifice cost with the permanent it spent on mana

**A spell Forge's AI casts can resolve with its sacrifice cost unpaid, and gen-3's records keep
those casts.** Deadly Dispute reads "As an additional cost to cast this spell, sacrifice an artifact
or creature." Forge's AI decides every part of a cost before it pays any part. It chooses the
permanent to sacrifice first, and its least valued permanents are often a Treasure or an Eldrazi
Spawn. It then pays the mana, and its mana payment can sacrifice that same Treasure for mana. The
sacrifice part then reports itself paid with a card already in the graveyard. Rule 601.2h lets a
player pay the parts of a total cost in any order, but every part has to be paid, and a permanent
cannot be sacrificed twice.

**It happens in ordinary games, not only when mana is short.** On a test board with one Swamp, a
Treasure and a creature, Forge's AI cast Deadly Dispute this way on every seed tried. The
2026-11-23 pilot played only AI against AI, and at least 17 of its 5,080 casts with a sacrifice cost
were paid this way, some with another untapped source of the paid colour. That count is a lower
bound: collection keeps one record per kind of mana ability per game, so most such casts cannot be
checked. Gen-3's random player, a player that draws its plays at random among the legal ones, pays its
mana through the same AI code and inherits the fault. Gen-3 leaves Forge's payment code as it is.

### An ability two saga chapters grant reaches the model with no text

**When two chapters of a saga grant a permanent the same ability, gen-3's records cannot say which
chapter granted it, and the model reads that ability with no text.** Song of Freyalise's chapters I
and II both read "Until your next turn, creatures you control gain '{T}: Add one mana of any
color.'" Forge builds the granted mana ability with no link back to the chapter that granted it.
Both chapters' scripts name the same ability, so the connector's key resolver has nothing else to
tell them apart by. A record of that mana ability therefore keys the saga's chapter keyword without
naming a chapter. That key matches all three chapter lines, so the lookup of the line's text finds
no single line and gives no text.

**The gap is small.** One of the 104,875 ability keys in the 2026-11-28 pilot's records was such a
key. An ability a single chapter grants, or an effect card a chapter makes, keys its chapter's line.

### Gen-3 leaves problems whose fix needs the cards converted again

**A keyword line's reminder text is filled by a Python copy of Forge's formatting, which can drift
from Forge.** The model reads a keyword line with values, such as `Ward:2` or
`TypeCycling:Basic:1 B`, through its reminder text with the values filled in. Forge fills that text
with one Java class per kind of keyword, about fifteen in all, and with its own cost formatting.
Gen-3's `src/effects/domain/keyword_formatting.py` re-implements those classes by hand. When Forge
changes one of them, the copy can fill a different text than Forge does, and nothing reports the
difference.

**Gen-3 keeps the copy because removing it changes every converted card.** Removing it means the
converter writes each printed keyword line's filled text into the card's provenance sidecar, the
file beside each converted card that lists its lines and the keys records name them by. That
changes the sidecars' digest, a hash over every sidecar of the conversion. A collection refuses to
add to a records directory collected against another digest, and `build-corpus` refuses such
records too. Gen-3's records collected before the change would therefore no longer build into a
corpus with the new conversion.

### The effects code calls an evaluation baseline a variant

**The effects code calls an evaluation baseline a "variant", a third meaning beside the two the
effects glossary gives the word.** The glossary's altered card is a real card's script with one
parameter changed, and its scenario variant is one version of a scenario's board. The `--variant`
flag of `train-effect-model` and `encode-abilities` is neither. It chooses between the shipping
model, `full`, and its four baselines. A baseline is the same model trained with part of its input
zeroed or with its text encoder replaced, so that the evaluation can measure what that part adds:
- `identity` replaces the encoder by a vector learned for each text, so it can memorize what a seen
  text does and knows nothing of an unseen one.
- `state-only` zeroes every ability's vector and reads only the board state.
- `no-state` zeroes the board state and the board's abilities, and reads only the acting ability.
- `taxonomy` replaces the encoder by a vector built from the ability's Forge API type and parameter
  names.

`evaluate-effect-model --variant-checkpoint NAME=PATH` names the checkpoint of the baseline to
compare against. The checkpoint field that records which one a run trained, the ability cache's
`.{variant}` file suffix and the error refusing a mismatched baseline checkpoint carry the same
word. Gen-3 keeps these names.

## Description of the experiment

### Gen-4 first decides whether to undo the connector refactor or to convert the cards again

**Nothing that collects can run until gen-4 chooses between the two options below, so the choice
comes before any other gen-4 work.**

**Undoing commit `80e0fab18` lets the gen-3 converted cards and records be used again.** It restores
`CardFace`'s eight-argument constructor and `FaceParser`'s call to it. The key code returns to
`6fd27a98c35f`, and gen-3's converted trees and records directories work as they did.
`CardFace.java` then keeps a CodeScene code-health score of 9.68 for the constructor's eight
arguments, the one file of the project's own code below 10. A CodeScene suppression comment on the
constructor does not lift the score.

**Keeping the refactor means converting the cards again and collecting into a new corpus.** The new
records go into new records directories. Gen-4 already plans a conversion that changes every
sidecar, described in
[The converter writes each keyword line's filled reminder text](#the-converter-writes-each-keyword-lines-filled-reminder-text),
and that conversion starts new records directories too. Doing both in one conversion costs a single
new corpus.

### Training draws more of the records a weak output field needs, from the whole corpus

**When a field stays weak, training shows more of the records that supervise it.** The idea is
established as adaptive data mixing and adaptive loss weighting. Large language-model pretraining
stores its data as separate sources and draws from each by a mixing weight. Methods such as DoReMi
(Xie et al., [DoReMi: Optimizing Data Mixtures Speeds Up Language Model
Pretraining](https://arxiv.org/abs/2305.10429), NeurIPS 2023) raise a source's weight while its loss
stays high against a reference model. Multi-task training, of which the output fields are a case,
balances the tasks' loss weights instead, with methods such as GradNorm (Chen et al.,
[GradNorm](https://arxiv.org/abs/1711.02257), ICML 2018) and uncertainty weighting (Kendall, Gal and
Cipolla, [Multi-Task Learning Using Uncertainty to Weigh Losses](https://arxiv.org/abs/1705.07115),
CVPR 2018).

**Four mechanisms are possible, from cheapest to most flexible.**

1. **A weight per field in the loss.** The trainer already computes every field's loss separately,
   so nothing on disk changes.
2. **A field factor in the weighted shuffle within a shard.** An epoch uses about a third of each
   shard's records, so this can raise a field's share about threefold and no further.
3. **Pools with mixing weights.** `build-corpus` writes the training stratum as several shard
   directories, one per pool, and files each record in the pool of the rarest field it supervises.
   Gen-2 already gives a legality record the rarest single mode on its board. The trainer draws each
   epoch's shards from the pools by weights a controller adjusts at each epoch boundary. A pool of a
   few hundred records can stay in memory and be mixed into every step.
4. **An index from field to records, possibly in a database.** A record would then count for every
   field it supervises, not only its rarest. The cost is reading scattered records across the whole
   corpus, where the trainer reads whole shards in sequence.

**Gen-3's rules index could supply the pools.** Gen-3's per-rule detectors give each record the
rules it exercises, which is the same index that sampling by field needs. The two would share the
choice between pools, an index and a database.

**Five constraints apply whichever mechanism is chosen.**

- **Calibration.** A field drawn at five times its natural share teaches the model that its outcome
  is five times as common. Each record's loss then needs an importance weight, its natural share
  divided by its drawn share. Loss weighting does not shift the base rates in the same way.
- **Memorization.** A rare field may rest on few distinct texts; poison comes from a handful of
  infect and toxic abilities. Raising its share repeats those texts. The ceiling has to be on how
  often each distinct text is seen per epoch, as gen-2's reuse cap is.
- **Reproducibility.** A gen-2 run repeats bit for bit from its seed. A controller driven by losses
  does not, because GPU arithmetic varies between runs. Changing the weights only at epoch
  boundaries, and logging them, lets a rerun replay them.
- **Weak against unlearnable.** A field can be weak because the snapshot lacks what decides it. The
  controller should boost a field only while its training loss keeps falling, and pass a field that
  stays flat to collection.
- **Validation stays out of the loop.** The controller reads training loss. If the card-disjoint
  validation steered training, it would stop being an unbiased measure.

**The controller computes each field's explained deviance as gen-3's control score does, on
training records.** Gen-3 scores each field that way on the card-disjoint stratum to judge
checkpoints, so the training side and checkpoint selection share their bookkeeping and keep their
data apart.

### A wide output list scores each member against the vector the input reads it by

**Each member of a wide output list is scored by comparing the head's output with that member's
input vector.** The score of subtype Goblin is the dot product of the head's output for the slot
with Goblin's row of the input's subtype table, plus a bias of its own. The score of a keyword is
the dot product with that keyword's `e`, the vector its reminder text encodes to. Each member keeps
its own yes-or-no probability, so an outcome that gains two creature types is two members answered
yes, and the loss, the explained deviance and the control score read the list as they read it in
gen-3. The change covers the per-entity `subtypes_gained`, `subtypes_lost`, `keywords_gained` and
`keywords_lost`, and the subtype and keyword lists of each created-objects group.

**Language models score their next token the same way.** Their output layer reuses the input
embedding table: a token's score is the dot product of the model's state with that token's input
vector, a practice known as weight tying (Press and Wolf, 2017). A rare token then gains from every
token whose vector lies near its own. Here a rare subtype gains from the subtypes the input has
learned to read alike, and a keyword never seen gained in training still gets a score from its
reminder text.

**Predicting the member's vector itself is rejected.** The head would output one vector, trained to
land on the member's input vector, or on the sum of the vectors when an outcome names several. It
has precedents: an image model predicting the word vector of its label (DeViSE, 2013), text
generation that predicts each word's vector and decodes the nearest word (Kumar and Tsvetkov, 2019),
and multi-label methods that predict a compressed sum of the labels. Three problems rule it out
here:
- A sum of two members' vectors can lie close to a third member, so reading the set back is a
  recovery step that can fail.
- A distance to a vector gives no probability, and the loss, the explained deviance and the control
  score all read a likelihood.
- The input vectors train at the same time as the head, so shrinking every vector toward zero would
  shrink the error without the model learning anything.

**A run with the tied lists is compared with a run without them, on one corpus and one selection
set.** The selection set is the frozen set of validation records the control score picks a
checkpoint on. The two runs are compared by the explained deviance of the four per-entity list fields and of the
created-objects head, read apart for the list members with the fewest training records. Each list
is scored as one loss term in both runs, so the comparison measures how the members are scored, not
how they are weighed in the loss.

### The model sees the board as one player sees it

**Gen-4 shows each record as one player sees it and masks what that player cannot see.** That
player is the point-of-view player, chosen independently of the player who acts in the record. The reader
replaces the other player's hand by a count of its cards, and drops the real faces of that player's
face-down cards with the lines printed on them. It may also mask that player's library top and the cards it
exiled face down. The records stay omniscient, so the change is in the reader alone and needs no
recollection.

**Three questions are open.**
- Which player a record is shown as: fixed for a whole game, drawn for each example, or both.
- What an outcome the point-of-view player cannot predict does to the loss, such as a random discard from the other
  player's hand or the card a tutor finds.
- Which of the rules catalogue's 68 hidden-zone rules become unlearnable from one player's view.

### The collector records each choice made during a resolution, and the choice is kept apart from the rules

**The collector writes, for each resolution, which player made each choice and what that player
chose.** The records then say which outcomes a choice decided. Zone accuracy and the rule tests are
scored separately on the records a choice decided and on the others, which measures what share of
the records the choices decide and how much they cost each output.

**Two ways to keep the choice apart from the rules are open.** The measurement decides between them,
and whether either is needed.
- The choice becomes an input. The effect predictor reads the choices made during the resolution,
  so the outcome given the choice follows from the rules alone. An output of its own predicts the
  choice, and that output is where the habits of Forge's AI are learned. A consumer asking what an
  ability will do reads the predicted choice, or sets the choice it wants to test.
- Each option gets a fork. A resolution with a choice is forked once per option, so that every
  option's outcome is recorded. It costs one fork per option of every such resolution.

### An output says how many cards from the top of a library are known

**The collector records what each player knows of each library's top, and an output field predicts
how many cards from the top a player knows.** A scry, a look or a reveal adds to that count, and a
shuffle clears it.

### The three outcome fields take their silent 0 once every record comes from the fixed collector

**`door_unlocked`, `entered_in_combat` and `became_blocked` take a silent 0 on a resolution's effect
half in a corpus whose records all come from the collector that writes every occurrence of their
events.** A corpus that still holds records from before that fix keeps the three fields without a
silent value.

### The control score reads the keywords' move shares

**Gen-4's control score scores how much of the right move each damage-step keyword produces.**
The combats gate 2 reads are frozen into the selection set for each half of both validation
strata, as the control score's other items are. Their stripped twins are prepared with the
host-side inputs, so each epoch's scoring runs one more forward pass for them. The share enters
the control score as an item of its own or inside the grid component, which changes the count of
equally weighted components. Every selection set is frozen again, so checkpoints chosen under
gen-3's control score do not compare with gen-4's.

### A forced resolution records its source's cost as paid

**Gen-4's collector writes a forced spell with the payment a cast of it would have made, so the
effect half can show what its source paid.** Where the live game cast the spell, the fork carries
that cast's payment. Which payment a forced spell the live game never cast should show is open: its
mana cost paid in its own colours is one choice, and the check is that forced and live effect halves
then read zero mana equally often. The change is in the connector, before gen-4's first collection,
so that no corpus mixes records written both ways.

### An ability built anew on a copy keys into the original card's file

**Gen-4's key resolver matches an ability Forge builds anew on a copy to the line the original card
prints.** Vesuva's copied mana ability then keys to `forest.txt spell 0` and reads the Forest's
text. The change is in the connector alone and needs no new conversion. It goes in before gen-4's
first collection, so that every record in the corpus keys these lines the same way.

### Forge's AI decides a sacrifice with the mana it needs set aside

**Gen-4's Forge decides a sacrifice, exile or discard cost without the cards its mana payment will
spend.** A trial payment of the mana, run before the decision, names the sources it would use, and
the cost part chooses among the others. A source that only taps for mana stays available to the
cost, because tapping does not move it: tapping Llanowar Elves for {G} and then sacrificing them is
legal. The random player draws its sacrifice the same way. Before each part pays, the payment also
checks that the cards decided for it are still where they were, and refuses the cast otherwise. A
refused spell's card goes back to the zone it was cast from, instead of staying in the stack zone
with nothing on the stack, as it does in gen-3. The change is in Forge's AI and cost code, before gen-4's first collection, so that no
corpus mixes casts paid both ways.

### Forge records which ability granted an ability to a permanent

**Gen-4's Forge keeps, on an ability an effect grants to a permanent, a link to the ability that
granted it, and the connector's key resolver follows that link.** Song of Freyalise's mana ability
then keys to the chapter that granted it and reads that chapter's text. The change is in Forge's
grant code and the connector, and needs no new conversion. It goes in before gen-4's first
collection, so that no corpus mixes records keyed both ways.

### The converter writes each keyword line's filled reminder text

**Gen-4's conversion writes each printed keyword line's reminder text as Forge fills it, into the
line's sidecar entry.** The Python copy of Forge's formatting then serves only the keywords granted
while a game runs, which no sidecar line describes. The change goes in before the cards are
converted for gen-4's first collection, so no collected record has to be given up for it.

### Gen-4 renames the evaluation variant to baseline

**Gen-4's flags and fields call an evaluation baseline a baseline.** `--variant` becomes
`--baseline` on `train-effect-model` and `encode-abilities`, and leaving it unset trains or encodes the shipping
model, which `--variant full` names in gen-3. `--variant-checkpoint NAME=PATH` becomes
`--baseline-checkpoint NAME=PATH`. The checkpoint field, the cache file suffix and the mismatch
error follow. Gen-4's loader then refuses gen-3's checkpoints and baseline caches, and gen-4 trains
and encodes its own. The effects glossary has no entry for baseline and needs one before the
rename.

## Result

Gen-4 has not run.

## Future plans

None yet.
