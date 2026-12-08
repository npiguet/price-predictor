# October 20, 2026 — Gen-2 charts, probes, ladder check

**TL;DR:** I spent the day making the gen-2 report readable and adding probes
for evasion, targeting, colour pips and zones. A late question about the
trunk beating the heads exposed an error in how the ladder read damage.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

I started by looking at the loss trajectories and decided the validation
metric was barely usable: past the first twenty epochs or so I could not read a
trend anywhere. I asked whether the learning rate was too high. The answer
that went into the record was to add a row of training-loss charts. After a
short warmup the rate stays at its peak, so the weights never settle. Training
loss is averaged over an epoch's 5,000 steps and hides that, while validation
scores one snapshot. When the B runs drop to a tenth of the rate, training loss
falls by about a tenth in the first epoch, which fits.

The same charts showed something else. For the 64-wide runs, B starts low and
creeps up. For the 128-wide runs, B starts low and trends very slightly down. I
asked for it to go into the record. The write-up gives two causes. Each
continuation starts from its parent's kept epoch, the luckiest point of a noisy
series. And most of B's rise is in the gate field, so it is confidence on
unseen texts and not worse understanding. Probes and the death rule did not get
worse. One seed per width cannot say whether width or seed separates the two.

Most of the rest of the morning was chart polish. The death heatmaps needed a
hard break at 50%, so I asked for a hue switch with brightness still
continuous. I then asked whether orange looks brighter than blue at equal
lightness and whether a colour space accounts for that. The scale was rebuilt
in OKLCh. With it, both B-last checkpoints clearly nail that metric. I
renamed runs A and B to A64 and B64 in both documents, for consistency.

The toughness sweep was messy. Nothing explained an "activated ping", there was
no 0.5 line, and one line per probe was too much. It became a band per
toughness with a median line. I replaced the unreadable second damage-sweep
chart with shaded right and wrong quadrants on the first one. Then it was
visually clear that only the two B-last checkpoints have every dot in the green
quadrants. I wanted the B-best checkpoints in too, but with so many lines I
asked for a way to highlight the passing ones. The failing ones were drawn
faint. I also asked for B-best subcharts on the toughness sweep, then the A runs
too, which turned it into a width by stage-of-training grid. Smaller fixes: a
0.5 line on the boundary-by-epoch chart, de-overlapped combat-grid labels, and
a note on whose state the keyword chart reads, attacker or blocker.

Midday I turned to coverage. I asked whether we had probes for blocker
legality (flying and reach, horsemanship, fear) and for spells that restrict
their targets, such as "target artifact an opponent controls". We did not, so I
told it to build both, in either order, in parallel with training but one probe
at a time. The results: horsemanship and fear are paired with their answering
blockers, and intimidate is read as fear. Reach barely answers flying, and
shadow and can't-be-blocked change nothing. The protection rows came out
identical because the flag carries no colour. That led me to ask for the
protection colour in gen-3's keyword flags. Protection is not always from a
colour ("protection from everything", "from creatures"), and some of those are
rare, so it may need synthetic cards or training examples. On targeting, the
prediction follows control, but removing the card type a restriction names
barely moves it.

I then read the probes record and could not tell "trunk output" from "model
prediction". I asked for formal definitions of the four ladder rungs and spelled
out my reading. Board alone is the deterministic card vector (cost, power and
toughness, type) with no abilities. Board plus e adds one e vector per encoded
ability. The trunk adds the transformer over both. The model is the trained
heads. I also asked whether the first ones were measured with heads plugged
straight onto each representation. The record now says rungs 0 to 2 are read by
fitted probes, not the model's heads, and that rung 3 is the model's own answer.

In the afternoon I asked for more probes: whether affordability understands
colour pip requirements, and whether spells and abilities that act on other
zones (exile, draw, discard, mill) are understood. I also asked to fold these
and the earlier results into the report, with charts, and to run the probes on
the other checkpoints for comparable data. Across every gen-2 checkpoint, one
land fewer lowers the affordable verdict four to ten times as much as one land
of the wrong colour, and surplus off-colour mana makes an uncastable spell look
castable. Draws, discards, mills and zone moves are predicted well. The
script's card count and a retargeted player move the prediction only partly.

That evening I was bothered by "where the knowledge lives". For the last two
rows the trunk did better than the model heads. I said it really shouldn't ever
happen, at least not to that extent. The check added three explanations that
need no extra knowledge in the trunk: folds grouped by game, items scored alone
in their record, and a recalibrated head. It turned up a real bug. Every damage
item took damage, so the gate's doubt about whether the creature was hit scaled
the head's answer by noise the trunk probe never carried. Read as the amount
alone, the head's R² on B64's last epoch goes from 0.29 to 0.65, level with the
trunk's 0.67. The finding that the head used only a fraction of what the trunk
holds is withdrawn.

Late in the evening, the A256 run was folded into the record. It keeps its last
epoch at a card-disjoint loss of 3.563, the closest any wider line gets to the
64-wide one. Its boundary wanders like the other full-rate runs, and its e has
the highest participation ratio, 11.9. Earlier that morning the e256 arm had
already shown that four times the width of e adds no effective dimensions and no
probe gain.
