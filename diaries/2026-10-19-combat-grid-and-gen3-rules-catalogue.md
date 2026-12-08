# October 19, 2026 — Combat grid and gen-3 rules

**TL;DR:** Built and ran a combat damage probe over every gen-2 checkpoint,
and started gen-3 on a rules catalogue. Also reorganized the gen-2 records.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

The day started just after midnight with a question about whether the
legality heads can tell sorcery speed from instant speed from split second.
Option 2, the more complete one, was the right call, and I told Claude to
schedule the most thorough approach for gen-3 and leave gen-2 alone. Then I
pushed further: an "activation class" head is not enough. Plenty of abilities
say "activate only on your turn", or do different things depending on whose
turn it is, and Poison Frog has different static abilities active on my turn
than on the opponent's. That needs at least one new field at collection time,
the positive and negative examples for each condition have to be balanced,
and the board state has to say who controls what, whose turn it is, who the
active player is and who has priority. I was not sure whether those last
three are the same thing. Since gen-3 recollects everything anyway, I decided
not to keep any gen-2 records, which frees the record schema from
compatibility.

In the late morning I asked whether we had probes for combat damage like the
ones for direct damage spells. We did not, so I had the combat grid built and
run after B128, then on every checkpoint trained so far. The results: a
block's deaths follow power against toughness about as softly as a spell's
do, indestructible and deathtouch are learned, and first strike is not. The
model predicts a first striker dies as often as a creature without the
keyword. The training corpus has no real first-strike step where a blocked
first striker fights, so there was nothing to learn it from.

Building the probe also exposed a collection flaw. The combat snapshot is
taken at the first damage event, so in 26 of the 40 blocks the blocker already
shows the attacker's power as marked damage, while the attacker never does.
That probably explains why the attacker's death sits further from the rule.
In gen-3 the snapshot moves to the start of the damage step, and the trunk
gets the block pairing, because a card slot says a creature is blocking but
not whom it blocks. I will not retrain the 13 existing checkpoints for this,
so any fix to the combat training data waits for gen-3. I did ask to queue
e256-lethality, A256 and B256 after the current tasks, following the pattern
of the 64 and 128 arms. Later I asked for combat lethality copies to be added
to the gen-3 draft as an avenue, to be weighed in context.

The afternoon turned into a question about the training control. I wondered
whether the probes agree with the card-disjoint loss, since the probes are
what actually matters. I said I was starting to doubt the card-disjoint set:
there are only about 30k cards, maybe 10k distinct abilities, and the task is
a closed set, so withholding mechanically unique abilities and then scoring
how well the model transfers between ability types from prose alone seems an
odd test. The game-disjoint loss looks like the better control to me. I did
not want to change the gen-2 run plan, only to get options for gen-3. Of
the options I liked L1 and L4, wanted L5 for filling gaps where real examples
are scarce, and was unsure about L2 and L3. On the fix for the control
measure, I preferred finding a measure that reflects what we care about over
patching the old one. The main goal of gen-3 is to rebalance training examples
per rule so that no keyword counts as rare anymore, and that went into the
draft.

The other thread was the Comprehensive Rules. I asked for a new branch and a
worktree for gen-3 work that reads the rules and works out which training
examples would cover them. The focus is observable outcomes rather than player
decisions, with positive and negative cases such as a creature killed versus
not killed, or a target that becomes invalid on resolution, like with
Pyroblast. I allowed a workflow with up to four agents and said the results
must be stored so a later session can read them back. That produced the
catalogue: the rules split per unit, chapters 8 and 9 triaged out of scope,
and by evening all 3166 rules triaged with 1763 verified minimal-pair
scenarios. I asked to keep the verifier on Opus.

What I wanted from the write-up changed during the evening. First I asked for
a human-readable summary of the analysis and recommendations, and then wanted
it in the gen-3 document rather than a separate one, with the Forge source
findings left in the rules folder and referenced. Then I said the experiment
file should record three things: the gen-2 problems and the planned fixes, the
detailed steps taken, and the final results. I do not care how many agents ran
or who fixed whose mistake. I did want the process explained from download to
split to triage and scenarios, in terms of what it looked for and found. I
also noticed we had added records to collect the data but never discussed the
inputs and heads the model needs to predict those outcomes. And for
scenarios, I want to look through the collected samples first, steer the
gen-2 style forks to produce what is missing, and keep puzzle-style generation
as the very last resort.

While that ran, I also asked for the gen-2 experiment files to be made
readable for a person, aimed at something I could send to the Forge Discord
AI group. They had everything dumped by run, so the data moved into CSV files
and 17 charts, and the results are now organized by question. The record now
leads with the findings.
