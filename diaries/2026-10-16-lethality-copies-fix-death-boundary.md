# October 16, 2026 — Lethality copies fix death boundary

**TL;DR:** The rule-labelled lethality copies worked: e64-lethality now
predicts a death by comparing damage with toughness. The remaining blur
looks like a fit problem, so I queued two long continuation runs.

I started the day with the e128 write-up. Doubling the width of `e` to 128
numbers did not improve the loss: e64 reached 3.734 and e128 3.891, and the
two swapped the lead seven times, so the gap sits inside the epoch-to-epoch
swing. The wider `e` was more spread out and the linear probe read amounts
better (damage R² 0.62 against 0.49), but poison and blocking legality got
worse. My read, and Claude's, was that the limits are the training data
(damage is almost always lethal in Forge games) and the missing board text,
not the width. That made me doubt that e256 was worth its 15 hours, and I
never authorized it.

While e64-lethality trained overnight I asked whether it had less
epoch-to-epoch variation than the other arms. Claude measured it: over
epochs 4 to 16 the typical change was 0.15 against 0.21 for e64, with no
large jump. It was one run per arm, so I took that as a hint, not a result.

The real test came at 19:00, when e64-lethality finished (best card-disjoint
loss 3.699 at epoch 28, against 3.734 for e64). The per-record toughness
curves now fall at, or within one point of, each spell's own damage, where
e64's fell at toughness 4 to 6 whatever the damage. First strike and double
strike agreement also rose, which makes sense, since both are the same
damage-against-toughness comparison. So the copies fixed what they were
built for, at no cost to the overall loss. I then queued e128-lethality
behind it.

I asked for a damage-by-toughness table with the predictions in the cells.
It showed the difference plainly: e64 reads the columns and ignores the
rows, while e64-lethality has the diagonal. I had it added to the gen-2
record for every trained model, and Claude moved the script into the repo
so the grid can be reproduced.

The diagonal is still soft, and the lethal side tops out near 0.8. I asked
whether a deeper trunk would help, since toughness reaches the model
outside `e` and the trunk is cheaper to enlarge than the encoder. Claude's
cheap test was to run the same grid on the training copies themselves. It
ran alongside the e128-lethality training, and the answer was that this is
a fit problem, not generalization. Even on records it trained on, the model
spreads its answer over about one toughness point around the threshold. The
0.8 ceiling comes from the "affected" prediction, not the "died" one: 10 of
40 training records get under 0.5 for the target being affected at all,
probably the activated pings.

I asked whether more training could help. Claude ran the boundary metric on
the saved e64-lethality checkpoints, and the gap between lethal-by-1 and
short-by-1 widened at every one (0.24, 0.35, 0.39, 0.42 at epochs 10, 17,
24, 28). Early stopping watches the overall card-disjoint loss, which
plateaus while this comparison keeps improving. I decided on two
continuations: run A, 20 more epochs at the same learning rate with early
stopping off, then run B, resumed from A's best checkpoint at a tenth of
the learning rate, to see if that buys anything. Claude added flags for
this and queued both behind e128-lethality.
