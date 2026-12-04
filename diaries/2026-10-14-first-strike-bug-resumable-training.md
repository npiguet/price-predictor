# October 14, 2026 — First-strike bug, resumable training

**TL;DR:** Claude's gate-2 check turned up a collector bug that mislabelled
first-strike damage, so I fixed it and repaired only the built corpus. My
machine shut down overnight and killed the e64 retrain, so I had resumable
training built and restarted the run.

The day began with a bug report. The agent working on gate 2 found that the
Java collector tests for combat damage by looking for the phase name
COMBAT_DAMAGE, and Forge's first-strike step is COMBAT_FIRST_STRIKE_DAMAGE,
which doesn't contain it. In that step only damage to a player opened a record,
so the model was being taught that an unblocked first striker never changes
the defender's life. It affected about 10% of games and roughly 4,000 of the
892,000 training records. Claude offered three options and I asked first
whether a script could repair the data. Most of it could: the missing life
loss is derivable exactly from the damage already in each record, while the
creature-only first-strike fights simply aren't in the data. I decided to fix
the Java, repair only the built filtered corpus, since I'm not collecting
again for gen-2, and write a note in the gen-3 draft explaining the problem and
the partial fix. The repair touched about 2.3% of training records and dropped
a couple of thousand blocked-fight ones.

I told Claude it could launch the e64 retrain itself and send 30-minute
reports, since memory problems were gone. It ran as a detached process. Epochs
1 to 8 tracked the first run closely, the two swapping the lead within the
usual 0.1 to 0.2 epoch-to-epoch wobble. Then my computer turned off overnight
and the run died at epoch 9. The trainer saved only model weights at new
bests, so there was no exact resume. This was the fourth time a run had been
cut short and the sweep still had several 11 to 16 hour arms, so I picked the
option that restarts from scratch but adds a resume file written every epoch.
The test was that an interrupted-and-resumed run reproduces an uninterrupted
one bit for bit. The restart matched the interrupted run's first epoch to
within GPU arithmetic noise.

While it trained I asked about seed variance, since I'm curious whether
industry trains several runs and keeps the best. Claude's answer was that it
is common for cheap models, but the winner is partly lucky on validation, and
ensembling is the more reliable gain. My real question was how to tell a
hyperparameter change from random variance. The last epochs of one run only
give within-run wobble, and seed variance needs a second run. I'll decide later
whether to do it, but asked for it to be written up as an optional final stage
of the gen-2 record, with a paired bootstrap over held-out texts as the cheap
first step.

Later I asked whether gen-3 early stopping should use a mix of the printed
metrics. Claude's view was that most of them wouldn't help: game-disjoint loss
rewards memorising texts, and F1 and zone accuracy duplicate terms already in
the card-disjoint loss. What would help is smoothing the stopping signal, since
the loss swings as much as it improves, and scoring each output field
relative to its own floor so small fields can't collapse unnoticed. I had both
added to the gen-3 draft and pushed.

I also asked about the "observed mana" probe bug I didn't recall. It reads an
amount field that events don't carry, so every mana event counts as one, and
dual lands and thousands of empty events raise questions that may be collector
bugs. That probe already produced nothing usable, so I had it written down for
gen-3 rather than fixed. Before compacting the session I pre-authorized
launching e128 when e64 finishes, with the plan saved to memory.

By evening e64 was still improving: epoch 22 matched the first run's best on
held-out cards, and epoch 24 reached 3.78, below it. The per-field comparison
was mixed: colours gained, tap state and life were better, power and toughness
slightly worse, which I hadn't expected given the thermometer codes.
