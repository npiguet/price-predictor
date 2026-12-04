# October 18, 2026 — Effects continuation runs and width

**TL;DR:** Run B finished and was written up, and the e128 continuation
(A128) trained all day. I used the waiting time to work out why the encoder,
the trunk and `e` have the widths they do.

Most of the day was Claude's half-hourly status reports on the two chains. Run
B, the continuation of the 64-wide lethality model at a tenth of the learning
rate, ran from epoch 43 to 62. It stayed below run A on every loss at matching
epochs, but its best card-disjoint loss came at its very first epoch, 3.506,
only 0.013 under run A's 3.519. After that the card-disjoint loss crept up to
about 3.62 while the training loss kept falling, so the extra epochs bought
fit to the training cards and nothing on held-out ones.

Where run B did pay off was the death boundary, the damage-versus-toughness
rule. Across its epochs the error against the rule stayed in 0.088 to 0.108,
against 0.113 to 0.163 for run A, and the boundary barely moved between
checkpoints. Its last epoch had the lowest probe-grid error of any checkpoint,
0.165 against 0.234 for run A's last, and its damage sweep flips to "dies"
between 3 and 4 damage on a toughness-4 creature, where the rule says it
should. So which checkpoint I keep matters far less than it did for run A.
The costs were poison (the lowest share of its floor removed of any 64-wide
run) and a little of the blocking-legality recovery. Double strike failed gate
2 at the best checkpoint (44%) and passed at the last (81%), the same
pattern as run A. It has only 294 qualifying records, so I'm treating it as
noise.

At 06:08 I asked for two more runs like A and B, but on the e128-lethality
model. A few minutes later I added that I wanted probes on both the best and
the last checkpoint of all four continuations, which cost about 70 minutes
extra per run. Claude queued it as one chain.

A128 resumed e128-lethality from epoch 27 at the same learning rate. Its
first new epoch already beat the old best (3.739 against 3.835), and epoch
30 set the run's best at 3.708. After that the card-disjoint loss swung
between 3.71 and 4.02 while the training loss fell from 3.54 to 3.15. Claude
first read the drift as overfitting, then took it back when epoch 36 bounced
down, and the run ended with the best still at epoch 30 and the last epoch at
3.802. The 64-wide line stays ahead on loss, 3.506 and 3.519 against 3.708.
Run B128 will start from epoch 30.

In the middle of the day I started asking about widths, because I wasn't
clear on what the 256 means. Claude explained that it isn't a count of
inputs. The sequence limit is 512 tokens, and the 256 is the size of each
token's working vector. `e` is the encoder's [CLS] vector squeezed down to 64
or 128, and the trunk then projects it back up to 256 with a learned map. I
pushed on it twice. First I asked whether `e` being narrower than the tokens
and the trunk is counterproductive, given that an ability is more complex than
one token. Claude's answer was that the evidence says no, but only an e256 arm
would settle it. e128 didn't beat e64 on loss in either pair, `e` spreads over
about 9 to 11 effective directions whatever its width, and the death-boundary
problem responded to training rather than width. Then I asked why the token
width isn't scaled down along with `e`. The answer was that encoder width
costs only at training and encoding time, since the cache is computed once,
while `e` width costs every consumer on every board. Whether 256 is more than
the encoder needs is untested. Claude offered two new arms, e256-lethality and
a 128-wide encoder, both needing my go-ahead; I haven't given it.

Late in the evening I asked what the "mean pairwise cosine" in gate 3
measures. It is the average cosine over 10,000 random pairs of different
ability texts, a collapse detector that should stay at 0.5 or below. The
values run from 0.465 for e64 at epoch 25 down to 0.287 for A128's epoch 30.
It doesn't centre the vectors, which is why the top-component share is the
companion check, and it says nothing about whether the spread encodes the
right things.

Past midnight, A128's last-epoch probes passed evaluation. Double strike
flipped the opposite way from the 64-wide runs here: 79.6% at the best
checkpoint and 59.9% at the last. The first read of A128's boundary metric
showed it moving between epochs as much as run A's did, and its best-loss
checkpoint, epoch 30, predicts a death for hits one point short of lethal 73%
of the time. That is among the worst positions in the run, and B128 starts
from it. What I want to see is whether a lower learning rate can pull a badly
placed boundary back, or only holds it where it starts.

At 01:01 I asked whether the legality heads can tell sorcery speed from
instant speed from split second, so the model could say reliably that
sorceries are off the table with a non-empty stack or on the opponent's turn.
They can't. The `can_play` label is Forge's `canPlay()`, which covers split
second and script-level timing restrictions but not the default rule that
spells are sorcery speed unless they're instants or have flash. The AI's hook
fires after its own timing check regardless of the result, so a sorcery it
considered on the opponent's turn is recorded as playable. The random seat
makes the same mistake. Every `can_play = false` example in the corpus also
comes from the random seat. The inputs (phase, stack size, card types, flash,
`SorcerySpeed$` in `e`) are enough to learn timing, and only the label is
wrong. Claude's suggested fix was to relabel by the rules at corpus-build time,
the way the lethality copies work, and I haven't decided yet between that and
a note in the gen-3 draft.
