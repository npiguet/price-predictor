# Ability effect model — gen-3, run 2

Run 2 is gen-3's second training run. This document holds its result, which is part of the Result of
the [gen-3 record](../2026-10-30-effect-model-gen3-design.md). That record's Result summarises it,
and the record's Background and Description say what the run set out to test. Run 2 trains the
same model on the same data twice, with the same seed, at two learning rates: scale-1
(`2026-12-16-lr-scale-1`) at 1e-4 and scale-2 (`2026-12-18-lr-scale-2`) at 2e-4. The data named
below lives beside this document, in `data/`, and [`README.md`](README.md) says how to regenerate
it.

## TL;DR

Games of cards the model never trained on lose more than unseen games of cards it did train on, by
a steady margin from the first epochs, at both learning rates. Measured against each stratum's own
constant prediction, the model explains at least as much of the first kind's outcomes. Most of the
margin therefore comes from which records each stratum holds, not from reading new text. Only the
rule tests score lower on unseen cards, and nothing run 2 measures says whether the encoder or the
trunk pays for that.

## Games of unseen cards lose more than games of known cards from epoch 5 on, yet the model explains as much of their outcomes

**At both learning rates, games whose cards training never saw lose more than games training never
saw played with cards it did see, by a nearly steady margin from epoch 5 to the end.** Measured
against each stratum's own constant prediction, the model explains as large a share of the first
kind's outcomes as of the second's, slightly larger. The rule tests are the one measure that scores
lower on unseen cards, by about the same amount all run.

The two kinds of game are run 2's two validation strata. The card-disjoint stratum holds games whose
cards training never saw. The game-disjoint stratum holds games training never saw, played with cards
it did see. The validation loss below is the loss as the run logs it: each output term's loss is
divided by the loss a constant prediction reaches on a sample of training steps, and the results are
summed. It is therefore not in nats, and its rare terms weigh up to 25 times as much as a nat
([run 1](run-1.md#the-card-disjoint-loss-rises-from-epoch-25-only-as-the-run-scales-it-and-falls-all-run-in-nats)).
Both strata divide by the same denominators.

| epoch | scale-1 card-disjoint | scale-1 game-disjoint | scale-1 margin | scale-2 card-disjoint | scale-2 game-disjoint | scale-2 margin |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 31.55 | 26.11 | 5.44 | 30.32 | 24.66 | 5.67 |
| 10 | 25.47 | 19.99 | 5.48 | 24.87 | 18.99 | 5.89 |
| 30 | 22.54 | 16.65 | 5.89 | 22.66 | 16.72 | 5.94 |
| 50 | 21.79 | 16.86 | 4.93 | 23.66 | 16.76 | 6.90 |
| 70 | 22.46 | 17.39 | 5.07 | 22.80 | 16.55 | 6.25 |
| 90 | 22.40 | 16.72 | 5.68 | 23.37 | 16.94 | 6.44 |

*Validation loss as each run logs it, per stratum, and the card-disjoint loss's margin over the
game-disjoint loss. Data: `data/training-epochs.csv`.*

The control score's four components, scored on each stratum's selection half, show where the
unseen cards cost something. The probes score the model's readings on the probe records, as
an AUC or an R² per probe type. The grids score its readings on real boards edited one step at a time
for damage, combat and evasion, against the known answer. The rule tests score, per rule, how well
the outputs rank the records where the rule fires above those where it does not. Explained deviance is `1 − loss / constant loss` per output term, with
the constant fitted on the stratum's own records, averaged over the terms.

| run, epoch 90 | stratum | probes | grids | rule tests | explained deviance |
|---|---|---:|---:|---:|---:|
| scale-1 | card-disjoint | 0.905 | 0.452 | 0.748 | 0.579 |
| scale-1 | game-disjoint | 0.885 | 0.459 | 0.810 | 0.567 |
| scale-2 | card-disjoint | 0.909 | 0.479 | 0.745 | 0.599 |
| scale-2 | game-disjoint | 0.888 | 0.487 | 0.806 | 0.585 |

*The control score's components per stratum at epoch 90. Data: `data/training-epochs.csv`.*

**The game-disjoint stratum measures board reasoning, and the card-disjoint stratum measures board
reasoning plus reading text the model never saw.** Every ability text in a game-disjoint game was in
training, so the encoder already holds a trained vector for it. What is left to get wrong there is
the trunk's and the heads' reading of the board, together with the randomness of the outcomes
themselves. A card-disjoint game carries all of those errors and adds the cost of reading new text.
The cost of reading new text is therefore the difference between the two strata, never the
card-disjoint loss on its own.

**The two strata also hold different records, and the explained deviance shows that this accounts
for most of the loss margin.** A stratum whose outcomes are harder to predict raises the constant
prediction's loss as well as the model's. Explained deviance divides each term by the stratum's own
constant loss, so it removes that effect. On that measure the model does at least as well on unseen
cards as on known ones, at both rates and at every epoch from 7 on. The card-disjoint records
are harder to predict for any model, a constant prediction included, and the model removes as large a
share of that difficulty as it does on known cards. The probes agree: they score
higher on unseen cards, and the grids are nearly level. Under run 1's earlier output heads, the
game-disjoint loss even sat above the card-disjoint loss until about epoch 50.

**The rule tests are the only measure on which unseen cards score lower, by about 0.06 at both rates
and from epoch 10 on.** That shortfall may be the cost of reading new text. It may also come from
the strata's different records, since each stratum's rule tests are built from its own records.

**Whatever reading new text costs, run 2 cannot say whether the encoder or the trunk pays it.** A good
reading takes two steps. The encoder must turn the new text into a vector that says what the ability
does. The trunk must then use a vector from a region it never met in training. A failure at either
step lowers the card-disjoint scores in the same way, and run 2 holds no measurement that separates
them.

**Doubling the learning rate raises the card-disjoint loss but not the cost of unseen cards on any
other measure.** From epoch 40 on, scale-2's card-disjoint loss sits on average about one unit above
scale-1's, while its game-disjoint loss sits slightly below. Its explained deviance on card-disjoint
games is higher than scale-1's at every one of those epochs, and its rule-test shortfall is the
same. The higher loss therefore does not show as a worse reading of unseen cards on any measure that
removes the difference between the strata's records.
