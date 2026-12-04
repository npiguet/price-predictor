# October 15, 2026 — e64 results, lethality copies

**TL;DR:** e64 finished and e128 started, with failed gates no longer
stopping anything. Claude found that the model never learned damage against
toughness, so I approved rule-labelled training copies as a third e64 arm.

e64 stopped early after epoch 30 with its best at epoch 25, a card-disjoint
loss of 3.734 against the first run's 3.927. Claude's reading was that the
gain comes from training ten epochs longer, not from the corrected inputs,
since the two runs are equal at matched epochs. Gate 3 then failed narrowly,
with the top principal component at 30.03% against a 30% limit, and that
stopped the arm. I decided gates should no longer be hard stops: the training
principles are already verified, so the numbers should be run and written down
without interrupting. Evaluation now reports the failure and exits 0.

The knowledge probes showed the model predicting deaths better, but the damage
sweep still had no step between damage 3 and 4, and the toughness sweep was
flatter at low toughness. e128 launched automatically after the probes.

I used e128's epochs to ask questions. On what deviance measures, I learned it
is a Poisson deviance on about 28 of the 46 fields, scored on size only, so
the wrong direction costs nothing; it is a gen-3 blind spot. When e128 looked
no better than e64, I guessed it needed more training. Claude disagreed: the
two arms share an encoder and differ only in the final projection to e, and
the loss is mostly decided by the board. I concluded the next axis to tweak is
encoder size, and Claude proposed depth, 6 layers, as the better first bet.

My question about board abilities led to the day's biggest finding. I expected
legality to depend on abilities on the board. Claude checked the collector and
found it writes only a permanent's spell and activated abilities, so statics,
triggers and replacements, on 26% of sampled permanents, never reach the model.
I chose to fix that at collection for gen-3 and add a board-abilities probe now
as the baseline. On e64, attack legality had a loss of 0.99 under a non-keyword
static against 0.63 with no restriction, and replacements on the board doubled
the death error.

Claude's second finding explained the damage sweep. Joined to each record's
damage amount, the toughness sweep gave the same curve whatever the amount. The
model had learned that a targeted creature dies unless toughness is about 5 or
more, because Forge's AI mostly aims removal at things it can kill. Claude
proposed counterfactual copies redrawing the amount and toughness, with death
labelled by the rules. It warned the model might learn the rule as written
rather than as Forge plays it, and I answered that this is exactly what we are
targeting. Only about one training record in 400 qualifies, so each gets eight
copies. It runs as an e64-lethality arm queued behind e128.

e128 stayed neck and neck with e64 all day, trading the lead by 0.1 to 0.2.
