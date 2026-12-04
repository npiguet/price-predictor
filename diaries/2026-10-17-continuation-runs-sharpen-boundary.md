# October 17, 2026 — Continuation runs sharpen boundary

**TL;DR:** e128-lethality confirmed the copies work at width 128, and run A's
20 extra epochs sharpened the death boundary. Its position still moved
between epochs, so run B at a tenth of the learning rate started at 23:18.

e128-lethality finished at 10:34 with a best card-disjoint loss of 3.835 at
epoch 22, between e128's 3.891 and e64-lethality's 3.699. Its damage grid
has the diagonal, and the one-damage pings that e64-lethality got wrong now
kill a toughness-1 creature. Its boundary sat one toughness point early on
the probe set, but the lethal-by-1 minus short-by-1 gap matched
e64-lethality (0.41 against 0.42), so the position reflected where that
checkpoint happened to stop. Blocking legality came back to e128's level,
which means e64-lethality's drop to 36% was run-to-run noise, not an effect
of the copies. Double strike dropped to 55%, so e64-lethality's first-strike
and double-strike gains did not repeat, and I had that guess removed from
the write-up.

Claude launched two heavy analysis jobs while run A was starting, and the
system killed both for low memory. I told it to rerun them one at a time and
to stick to one job at a time from now on, because having processes killed
wastes more time than parallel running saves. That is now a standing rule.

Run A started at 10:34 from e64-lethality's epoch 33. Claude pointed out a
problem for run B: it would start from A's best epoch, but A only saves
that state when it beats 3.699. If A never did, B would start from epoch 53.
I chose to decide when A finished. As it turned out, A beat it at epoch 36
and again at 40, and at epoch 42 it hit 3.519, the lowest card-disjoint
loss of any arm. After that the loss stayed between 3.59 and 3.76, so
epoch 42 looks like a low point in the swing, not a new level.

I asked whether game-disjoint was improving. Five-epoch averages showed it
drifting down by about 0.1 since epoch 24 while the training loss fell by
about 0.5. Neither validation set had turned upward, so it was not
overfitting yet, but most of each epoch's gain went to the training
records, and the game-disjoint set improved at about the same rate as the
card-disjoint one.

I also asked that, when A finished, the probes run on its most trained
checkpoint (epoch 53) and not just the best one. Claude queued that, with
everything serialised, which pushed run B's start back several hours.

The boundary results were the point of the whole exercise. From epoch 40 on,
the gap between lethal-by-1 and short-by-1 on the training records was
mostly above 0.5, where e64-lethality topped out at 0.42, and the error
against the rule fell to 0.11 to 0.14. But the position kept moving. The
share of exactly-lethal hits predicted to die ranged from 0.50 at epoch 47
to 0.91 at epoch 53. On the probe set, epoch 42 switched to "dies" one point
of damage late against a toughness-4 target, and epoch 53 one point early.
My working interpretation, from Claude, was that the learning rate is high
enough to keep shifting the boundary as a whole while each step sharpens
it. Run B is the test of that.

Other results from run A: blocking legality recovered to 66% and 63% of its
floor removed at the two checkpoints, against 36% in e64-lethality, and the
trunk carries about two thirds of the damage-taken information, more than
any earlier arm. Double strike failed gate 2 at epoch 42 (63%) and passed at
epoch 53 (82%), but with only 294 qualifying records it swings a lot between
checkpoints. Three of the four activated one-damage pings are still
predicted to leave a toughness-1 creature alive.

Run B started at 23:18 from epoch 42 and trains to epoch 62. Its first
epoch already reached card-disjoint 3.506 against run A's 3.669 at the same
epoch, though that is one epoch and inside the usual swing.
