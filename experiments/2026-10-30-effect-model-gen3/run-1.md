# Ability effect model — gen-3, run 1

Run 1 is gen-3's first training run. This document holds its result, which is part of the Result of
the [gen-3 record](../2026-10-30-effect-model-gen3-design.md). That record's Result summarises it,
and the record's Background and Description say what the run set out to test. The data and charts
named below live beside this document, in `data/` and `charts/`, and [`README.md`](README.md) says
how to regenerate them.

## TL;DR

Run 1 reaches a control score of 0.64 and was still improving slowly when its 100 epochs ended. It
predicts timing, cost and target legality almost perfectly and combat well. It does not learn
evasion, blocking legality, coloured mana or first strike. Its relations carry a quarter of the
score, mostly through the combat and damage grids. The card-disjoint loss rises only as the run
scales it: rare terms of the created-objects head count up to 25 times per nat, and that head's loss
on the tokens of cards training never saw grows. Four yes-or-no fields of the same head predicted worse
than a constant for 35 epochs before they learned. Gate 1 and a baseline are not measured.

## Run 1 reaches a control score of 0.64, still rising slowly when its 100 epochs ended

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

![Four panels, one per control-score component (probes, grids, rule tests, explained deviance), each with one curve per validation stratum over run 1's 100 epochs](charts/control-components.png)

*Run 1's control-score components per epoch, on each validation stratum's selection half. Data:
`data/training-epochs.csv`.*

**The four components level off at different times.** The probes and the rule tests rise steeply for
about 15 epochs, then slowly. On card-disjoint games, the rule tests stop rising from about epoch
60. The grids climb almost in a straight line through all 100 epochs, and they are the component
still rising at the end. Explained deviance swings until about epoch 65 and then holds level. Most
of those swings come from the created-objects head
([below](#four-yes-or-no-fields-of-the-created-objects-head-predicted-worse-than-a-constant-for-35-epochs-before-they-learned)).

**The reporting halves confirm the selection halves' scores.** No checkpoint choice ever read the
reporting halves. Their control score is 0.642, against 0.641 on the selection halves.

| stratum (reporting half) | probes | grids | rule tests | explained deviance | stratum score |
|---|---:|---:|---:|---:|---:|
| card-disjoint | 0.891 | 0.406 | 0.751 | 0.498 | 0.636 |
| game-disjoint | 0.876 | 0.409 | 0.773 | 0.535 | 0.648 |

Data: `data/reporting-items.csv` (each item of the reporting halves,
with each stratum's four components and score).

## Run 1 predicts timing, cost and target legality almost perfectly, combat well, and evasion not at all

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

Data: `data/gate2.csv` (gate 2 per keyword), `gen3-probes.csv` (the
gen-3 probes on both halves of both strata), `reporting-items.csv` (the probes and the grid
variants).

## The weakest outputs are blocking legality, coloured mana, land plays and zone changes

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

Data: `data/reporting-items.csv` (every deviance item and rule test of
the reporting halves).

## Removing every relation takes a quarter off run 1's control score, and four families carry most of it

**With every relation removed, run 1's control score on the reporting halves falls from 0.642 to
0.486, and most of the fall is in the grids.** A relation is a typed link between two slots of the
input, such as a blocker to the attacker it blocks. Each attention layer holds a learnt key vector
and value vector per relation type. Where one slot attends to a slot it is linked to, the layer adds
them to the key and the value it reads. The vectors act nowhere else, so zeroing a relation type's
vectors is the same as removing its links. The relation ablation scores the epoch-96 checkpoint on
both reporting halves with every relation's vectors zeroed, then with each of the 31 relation
families' zeroed in turn. A family is one relation in both directions, such as "blocks" and
"blocked by".

![Five panels of horizontal bars, one row per relation family whose removal moves the control score by at least 0.002, plus every relation at once: the change in the control score, then the change in each of its four components divided by 4](charts/relation-ablation.png)

*Change in run 1's control score on the reporting halves at epoch 96 with a relation family's key
and value vectors zeroed, for the families that move it by at least 0.002, and by component, each
component's change divided by 4, its weight in the control score. Data:
`data/relation-ablation.csv`.*

**Four families carry most of the fall: targets, blocks, fought this turn and source of.** Removing
any other family moves the control score by less than 0.01. In the table, each component column
gives that component's own change, averaged over the two strata.

| relation removed | what it links | control score | probes | grids | rule tests | explained deviance |
|---|---|---:|---:|---:|---:|---:|
| every relation | | −0.156 | −0.059 | −0.395 | −0.083 | −0.088 |
| targets | a stack object's line to each of its targets | −0.034 | −0.021 | −0.114 | 0.000 | −0.003 |
| blocks | a blocker to each attacker it blocks | −0.030 | 0.000 | −0.107 | −0.011 | −0.002 |
| fought this turn | a creature to each attacker it blocked this turn | −0.020 | 0.000 | −0.072 | −0.007 | −0.002 |
| source of | a stack object's source card to the stack object's line | −0.018 | −0.029 | +0.015 | −0.012 | −0.047 |
| attached to | an Aura, Equipment or Fortification to what it is attached to | −0.003 | −0.003 | +0.005 | −0.003 | −0.012 |
| line of | a card's line to the card | +0.006 | −0.001 | +0.029 | −0.001 | −0.004 |

**Without blocks or fought this turn, the combat grids lose most at first strike and at the second
hit of double strike.** Both families link a blocker to its attacker, so with one of them removed,
the other still carries the pairing. With every relation removed, the double-strike second-hit
grids fall from about 0.88 to about −0.16. The four families removed one at a time cost 0.10
together, about two thirds of what removing every relation costs.

**Without targets, the damage grid and the death probe lose most. Without source of, the verdict
does.** With targets removed, the damage grid falls by 0.34 and the "creature dies" probe by 0.12.
With source of removed, the explained deviance of whether an action is affordable falls by 0.69,
and that of its failed checks and of whether a trigger fires by 0.39 and 0.32.

**The regeneration rule test rests on linked by text.** Linked by text links the line or card that
exiled, imprinted or remembers an object to that object. Rule 701.19a, regenerate, scores 0.97 on
game-disjoint games as trained. It scores −0.45 with every relation removed and 0.20 with only
linked by text removed.

**Removing line of raises the damage grid by 0.09.** It is the one family whose removal raises the
control score.

Data: `data/relation-ablation.csv` (every item and component of both reporting halves under each
variant).

**When an anthem leaves the battlefield in a record, run 1 tells which creatures lose toughness, and
the affects relation carries most of that.** Affects links a static ability's line to each permanent
the static applies to. The anthem probe reads 494 validation records in which an anthem leaves, with
2,449 creatures on their boards. It asks how well the predicted toughness change ranks the 231
creatures that lost toughness above the rest. As trained, the ranking is good. Removing affects
alone loses about a third of what it achieves above chance, and removing every relation loses more
than half. Removing attached to costs almost nothing.

**Run 1 predicts about a tenth of the toughness those creatures lose.** The 252 creatures the anthem
reached lost 1.10 toughness on average. The model's expected change for them is −0.10.

**On a board edited so that the anthem is destroyed, the relations do not help.** That probe
removes an anthem keeping a damaged creature alive and asks whether the creature now dies. With the
anthem gone from the board, no relation links it to the creature, so no relation can carry the
answer. The model scores near chance with or without its relations.

| relations | anthem leaves: AUC, toughness fell | anthem leaves: predicted change, reached creatures | anthem destroyed: AUC against the rule |
|---|---:|---:|---:|
| as trained | 0.849 | −0.100 | 0.561 |
| every relation removed | 0.645 | −0.009 | 0.627 |
| affects removed | 0.728 | −0.027 | 0.585 |
| attached to removed | 0.839 | −0.082 | 0.582 |

The recorded change of the reached creatures is −1.099. AUC is the probability that a creature
which lost toughness, or which the rule kills, is ranked above one that did not; 0.5 is chance.

Data: `data/anthem.csv` (both scenarios, every measure under each relation variant, and the record
and creature counts).

## Run 1 reads a real card's line and the same line as script to nearby vectors, not to the same one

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

Data: `data/surface-agreement.csv` (the summary by group),
`surface-agreement-api.csv` (by API type); the per-line pairs are in the probe's report directory,
`output/effects/gen3/reports/2026-12-09-rule-mask-hard/kept-epoch/surface-agreement/`.

## The card-disjoint loss rises from epoch 25 only as the run scales it, and falls all run in nats

**Run 1's card-disjoint validation loss, as the run logs it, rose from about epoch 25 while the
control score kept rising. Counted in nats per record, the same loss fell through the whole run.**
The logged loss sums one term per output field and per record-head term. Each term is the field's
loss divided by a denominator. The denominator is the loss a constant prediction reaches on the
run's startup sample, but never below the deviance floor of 0.04 nats. A term whose constant
prediction loses 0.01 nats is therefore divided by 0.04, and each nat of it counts 25 times in the
logged loss. Rescoring every kept checkpoint on the card-disjoint validation sample, term by term,
reproduces the logged loss and splits it by head.

![Two panels of run 1's card-disjoint validation loss per kept checkpoint, each with the total and the per-entity fields', created objects' and verdict's parts: on the left each term over its denominator, on the right in nats per record](charts/card-disjoint-loss.png)

*Run 1's card-disjoint validation loss per kept checkpoint, rescored, by head: as the run logs it
(each term over its denominator) and in nats per record. Data: `data/validation-terms.csv`.*

| head | logged, epoch 25 | logged, epoch 100 | nats per record, epoch 25 | nats per record, epoch 100 |
|---|---:|---:|---:|---:|
| per-entity fields | 15.39 | 16.14 | 4.283 | 3.573 |
| created objects | 9.90 | 14.35 | 0.498 | 0.723 |
| verdict | 4.61 | 5.50 | 0.684 | 0.713 |
| total | 29.90 | 35.99 | 5.465 | 5.009 |

**Three quarters of the logged rise is the created-objects head describing the tokens of cards
training never saw.** The head has one flag per token subtype, keyword and card type a created token
can carry. Of the 103 terms the card-disjoint sample varies, 57 divide by the floor, most of these
flags among them. Only 77 of the sample's 2,048 records create anything, so those few records carry every
one of these terms.

| terms | change in the logged loss, epoch 25 to 100 |
|---|---:|
| created objects: token subtypes (Thopter, Food, Cat, Elemental) | +1.48 |
| created objects: token keywords (flying, haste, menace) | +1.04 |
| created objects: token types (artifact, creature) | +0.83 |
| created objects: the rest (present, count, kind, power, toughness) | +1.11 |
| per-entity: mana produced, by colour | +1.17 |
| verdict (cost adjustment, has a legal target, trigger fired) | +0.89 |
| per-entity: every other field | −0.42 |
| total | +6.09 |

**On game-disjoint games, whose cards training saw, the created-objects head's part of the logged
loss fell from 13.5 to 2.6 over the same epochs.** The model learns which tokens the training cards
make. On a card it never saw, its loss on the token's characteristics grows instead.

Four per-entity fields still predict worse than a constant at epoch 100:

- bait counters (3.92 times the constant's loss);
- charge counters (1.92);
- blocker legality (1.59);
- taking the initiative (1.53).

The per-field losses per epoch are in `training-fields.csv`. The control score reads none of these
losses directly. Its deviance component reads only the fields whose constant-prediction loss lies
above the deviance floor.

Data: `data/validation-terms.csv` (each kept checkpoint's validation loss term by term, with each
term's constant and denominator), `training-epochs.csv` (each epoch's losses, the F1 of the affected
output in the `gate_f1` column, zone accuracy, control components and deviance by head),
`training-fields.csv` (each output field's card-disjoint loss term per epoch, as logged, the
affected output's under `gate`). The affected output is the per-entity head's probability that the
ability changed an entity, P(affected).

## Four yes-or-no fields of the created-objects head predicted worse than a constant for 35 epochs before they learned

**Four fields of the created-objects head predicted worse than a constant from epoch 6 to about
epoch 41:**

- whether an action creates anything;
- whether a created object is a token;
- whether it is one Forge scripts;
- whether it is a creature.

The head predicts the objects an action creates. Its other three fields are how many it creates,
and their power and toughness. The count stayed near or above a constant throughout. Power and
toughness fell below a constant only between about epochs 21 and 41. All seven fields recovered
together between epochs 42 and 50, and from epoch 64 on they stay between 0.54 and 0.87 on the
selection halves.

![Two panels, card-disjoint and game-disjoint, each with three curves of explained deviance per kept checkpoint: the four yes-or-no fields, the count, and power and toughness, with a line at 0 for a constant prediction](charts/created-objects-deviance.png)

*Run 1's created-objects head: explained deviance per kept checkpoint on each validation stratum's
selection half, for three groups of its fields, each group the mean of its fields as the control
score clips them (at −1). Data: `data/deviance-items.csv`.*

| epoch (card-disjoint selection half) | creates anything | token | scripted | creature | count | power | toughness |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | −0.01 | −0.08 | 0.03 | 0.41 | 0.14 | 0.46 | 0.45 |
| 8 | −0.74 | −0.52 | −0.74 | −0.27 | −0.36 | 0.16 | 0.10 |
| 25 | −0.19 | −0.23 | −0.29 | −0.49 | 0.26 | 0.01 | 0.07 |
| 36 | −0.70 | −0.85 | −1.00 | −1.00 | 0.17 | −0.18 | −0.12 |
| 50 | 0.15 | 0.30 | 0.27 | 0.34 | 0.32 | 0.37 | 0.39 |
| 96 | 0.70 | 0.71 | 0.71 | 0.82 | 0.63 | 0.64 | 0.67 |

On game-disjoint games the same four fields fall further, and sit at the clip of −1 for most of
epochs 33 to 38. The head's training loss fell smoothly through the same epochs, so the head
fitted the training records while its yes-or-no answers on validation games got worse than a
constant. Whether those answers fail by predicting objects where none are created or by missing
the ones that are has not been measured.

**The corpus's card-disjoint validation sample does not show the fall, and its game-disjoint sample
does.** On the card-disjoint sample, the seven fields never drop below 0.4. That sample weighs every record alike, and 77 of its 2,048 records create
anything. The selection half's deviance sample holds other records, each weighed by the weight
curation gave its sampling class. On the game-disjoint validation sample, where 31 of 2,048 records
create anything, the same fields do fall below a constant over the same epochs.

Data: `data/deviance-items.csv` (every control-score deviance item of each kept checkpoint on the
selection halves), `validation-terms.csv` (each field's loss and constant on the validation
samples).

## Run 1's `e` spreads over about thirteen directions and reads amounts worse than gen-2's

**Run 1's `e` spreads its variance over about thirteen equally weighted directions, slightly more
than gen-2's 256-wide checkpoints.** `e` is the vector the encoder computes for each ability line.
The measure here is the participation ratio, `(Σ variance)² / Σ variance²` over the principal
components. It counts how many equally weighted directions would give `e`'s spread of variance.

It is 12.8 over the 37,290 distinct texts of real cards and tokens. Gen-2's checkpoints sat between
9 and 12 ([gen-2
record](../2026-09-18-effect-model-gen2-improvements-design.md#gen-2s-e-spreads-over-two-to-three-times-gen-1s-directions-and-a-linear-probe-reads-a-lines-kind-cost-and-amounts-from-it-far-better)).
The first principal component holds 15.5% of the variance. 16 components hold 90%, and 32 hold 99%.

**A linear probe reads a line's target type and mana cost from run 1's `e` better than from
gen-2's.** It reads most amounts worse, by most for life, counters and damage. A linear probe fits
one linear model per script fact on `e` and scores it out of fold. The folds group lines by card, so
no card's lines are both fitted and scored. The chart compares run 1 with gen-2's best 256-wide
checkpoint, B256. The two generations' texts differ in their conversion, so the comparison is close
but not exact.

![Paired dots per script fact, gen-2's B256 checkpoint and run 1's epoch 96, for the accuracy of the API type, line kind, mode and target type and the R² of the mana cost and seven amounts](charts/linear-probes.png)

*Linear probes of each unique ability text's script facts from `e`, gen-2's best 256-wide checkpoint
and run 1's epoch 96. Data: `data/embedding-probes.csv` and
`../2026-09-18-effect-model-gen2/data/embedding_probes.csv`.*

The API type is a trained target in run 1. The script-API head reads it from `e` during training, so
the probe's 0.83 accuracy measures a trained readout, not something the encoder found on its own.
Grouping by API type in the UMAP projection and the nearest-neighbour lists has the same cause.

Data: `data/e-variance.csv` (the share of `e`'s variance per principal
component), `embedding-probes.csv` (every linear probe's out-of-fold score).

## The token table moved 13% over the run, and the relation tables grew from zero all run long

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

The smallest vectors belong to rare relations: bound to, mode of, goaded by.

The size of a vector says only that training moved it. Which relations the predictions use is the
relation ablation's question
([above](#removing-every-relation-takes-a-quarter-off-run-1s-control-score-and-four-families-carry-most-of-it)),
and the answer does not follow the sizes: removing must block, the largest, moves the control score
by less than 0.001.

| epoch | median token row moved | tokens never moved | relation key vectors, total size | relation value vectors, total size |
|---:|---:|---:|---:|---:|
| 8 | 1.1% | 626 | 7.5 | 8.2 |
| 19 | 2.7% | 623 | 12.3 | 13.3 |
| 40 | 5.5% | 621 | 18.0 | 19.5 |
| 60 | 8.1% | 621 | 22.1 | 23.9 |
| 80 | 10.6% | 621 | 25.5 | 27.5 |
| 100 | 13.0% | 621 | 28.3 | 30.5 |

Data: `data/checkpoint-tables.csv` (per kept checkpoint),
`relation-types.csv` (each relation type's key and value length against a slot's, at epoch 96).

**On real records, a relation's value vector is about a fifth as long as the value of the slot it
links to, twice its share at epoch 33.** The relation-size probe runs 256 validation records through
the checkpoints of epochs 33, 59 and 96 and measures every linked pair in each of the six trunk
layers.

**A relation shifts the attention towards the slots it links, without deciding it alone.** At epoch
96 the median bonus a relation adds to a linked pair's attention score is about a quarter of the
median spread of the attending slot's scores. In four of the six layers, one linked pair in ten gets
a bonus larger than that spread. With its relations, a slot puts about 60% more weight on the slots
it is linked to. The share of attention rows that put more than 0.9 on one slot barely
changes, so the relations do not make the attention lock onto one slot.

| epoch | value share | bonus | row spread | weight on linked pairs | the same, relations off | rows above 0.9 | the same, relations off |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 33 | 0.097 | 0.195 | 1.874 | 0.018 | 0.014 | 0.097 | 0.095 |
| 59 | 0.146 | 0.287 | 1.610 | 0.021 | 0.015 | 0.088 | 0.085 |
| 96 | 0.208 | 0.351 | 1.437 | 0.024 | 0.015 | 0.069 | 0.065 |

Each value is the median over the six layers of that layer's measure. Value share is a relation's
value vector's length against the linked slot's value. Bonus is the relation's addition to the
pair's attention score, and row spread the standard deviation of the attending slot's scores over
its row. The weights are the mean attention a slot puts on each slot it is linked to. Data:
`data/relation-size.csv` (every layer and measure at each epoch).

## Run 1 leaves gate 1 and the baselines unmeasured

**Gate 1 did not run on run 1, and no baseline curve sits beside its scores.** Gate 1 compares the
model with an identity baseline. An identity baseline learns one vector per ability line instead of
reading the line's text, so it measures how much reading the text adds. No baseline was trained on
the 2026-12-08 corpus. Without one, the scores above have no floor to set them against, other than
the constant prediction that explained deviance uses.
