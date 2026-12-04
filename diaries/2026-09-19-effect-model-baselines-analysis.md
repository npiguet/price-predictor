# September 19, 2026 — Effect model baseline results

**TL;DR:** The four ability-effect baselines finished training and I had Claude
compare them with the full model. Reading the ability text clearly pays off,
but the no-state baseline was trained wrong, and I chose not to redo it.

I opened by asking Claude to analyze the four baselines (identity, taxonomy,
state-only, no-state) and draw conclusions. The most important finding was a
bug rather than a result. The no-state variant zeroed the acting ability's
vector as well as the board abilities' vectors, while the spec says it should
keep the acting one. Its encoder received zero gradient on all 7,168 logged
steps, so it never learned anything and sat at a loss of about 9.04, the floor
for a model that sees no input. The unit test for it checked the wrong
behaviour, so it passed.

Among the other four, the full model won everywhere. On held-out cards it
reached a loss of 2.91, against 3.76 for taxonomy, 4.08 for identity and 4.36
for state-only. The gap between held-out cards and held-out games is about
0.29 for the full model and 0.30 for state-only, and only identity pays extra
(0.63), so the full model loses nothing special on text it has never seen.
These rankings aren't an artifact of unequal run lengths: at epoch 21 the full
model was already at 3.12, better than every baseline's best.

The per-field breakdown showed where text matters. Damage taken, life change,
whether an entity is affected, and the blocker fields are decided by the board
alone, with text adding 0 to 6 points. The fields whose value the ability
writes down, like which keyword is granted, how many counters, which zone,
gain the most, with keywords gained going from 36% explained for state-only to
92% for the full model. Identity even does worse than state-only on cards
milled, cards discarded and tapped state, because an unseen ability feeds it an
untrained random vector. That means gate 1, which is measured against
identity, slightly overstates what reading the text is worth.

The gate-1 rescoring job over all five checkpoints was killed when the machine
ran low on memory, and it was not restarted. Claude suggested fixing the mask
and retraining no-state, about 10 hours. I decided against it: it takes too
long and gains me very limited insight. I asked Claude to just add the results
to the experiments doc, and it did, including a state-only panel in the loss
chart. No-state is left off the chart because its loss of about 9 would
flatten the shared axis. The spec and the code still disagree about the
no-state mask, which remains an open loose end. I had Claude commit the doc
and charts.
