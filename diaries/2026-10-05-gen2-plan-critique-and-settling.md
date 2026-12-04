# October 5, 2026 — Gen-2 plan critique and settling

**TL;DR:** I had Claude critique the gen-2 effect-model design and the probes
design, then settled the plan: re-collect everything, drop the baselines, and
sweep embedding size. Seven review rounds on the two documents followed.

I started by asking whether the gen-2 plan was sound, whether it had a major
problem, and which meta-game probes were missing. Claude's verdict was that
the plan was sound, with the off-policy random seat as the most valuable
change. Its biggest objection was that changing the script text would
silently re-split the corpus. A fresh holdout key over already-collected games
turns the depletion split into the discard split that the first design
rejected, which could cost around half the trainable games. It also argued
that the relative-noise argument fails: water-filling assumes a fixed power
budget, and `e` has none, so scaling noise to the mean spread rewards
concentration. The critique was long and I asked for it rephrased more
concisely, and later asked which points were already in the documents and
which were new.

Then I changed the premises. I was willing to pay for collecting games from
scratch, since the new off-policy agent forces it anyway. I would not train
the baselines again: gen-1 confirmed the methodology and I don't see the
verdict changing. I don't care that gate numbers differ between generations;
they were always artificial and their thresholds arbitrary. What I will spend
training time on is a sweep, mostly of the embedding size and maybe the
encoder depth and width, with probes applicable to every trained model so I
can compare them. Claude said this removed the holdout landmine and reversed
its advice: do the masked-template holdout now, while collection is free. It
also said the probes could replace the baselines, since rung 0 of the ladder
is the state-only floor, and that a multi-model probe harness becomes a day-one
requirement. A wider `e` makes probes score higher for free, so each arm needs
a same-size control.

I went through the items one at a time. For rare combat keywords, I did not
want a separate evaluation set and asked whether weighting them in
`build-corpus` would do the same job; it would, and it costs far less. An
off-policy share of about 1/8 is fine, as long as two off-policy agents are
never played against each other. I want one overall probability for the random
seat, because per-decision knobs are too many arbitrary parameters, so the cap
on actions per turn was dropped. I'll choose the sweep winner manually instead
of fixing a selection rule now. The noise options needed explaining, and I
accepted option C: noise shaped like the cloud of `e` vectors, estimated with a
running average across batches. Claude suggested ramping the ratio over the
first epoch as cheap insurance. The auxiliary head from `e` to parsed values
sounded good to me, since if `e` carries that information it will probably be
useful for a future game engine.

The rarity discussion ended in a better idea. I said that what I want is for
the embeddings to understand each rule and keyword about equally, as if every
rule number in the MTG rulebook had the same number of examples, and
possibly balanced outcomes too, such as Bolt killing a creature versus not.
For training I don't need a typical sample of games, I need roughly uniform
coverage of the rules. Claude turned this into a plan: use Forge's own
mechanism types as the family key, balance at build time up to a reuse cap so
tiny families like dredge don't get memorized, report each family's shortfall
as a collection target list, and balance outcomes within each family. It also
noted that outcome balancing only has material to work with because of the
random seat. I had misunderstood the "permanent probe games" point, and Claude
clarified it concerns which records go to validation: the stratum should be
picked by a hash of the game id so rebuilds don't move probe games into
training.

I asked Claude to update both documents with the outcomes and to add a short
run plan to each, including the relevant gen-1 probes in the gen-2 plan. While
writing them Claude found that stage 0 must run before `convert` is re-run,
because the gen-1 corpus is keyed on gen-1's text, and that four tools the plan
assumes don't exist yet. I committed that, then had Opus subagents review both
files in a loop, five rounds and then two more at my request. Findings shrank
from 25 per file to about ten minor ones, but never came back clean. Real
fixes included a contradiction about multi-word keyword expansion, the wither
arithmetic, and five tables with missing header rows.

Two design decisions remain open. The ladder fits a linear probe and a small
MLP per rung, and the record doesn't say which score feeds the share. Claude's
recommendation is to report both with the MLP's as the headline, using one
probe type consistently across a ladder. The other is whether gen-2 builds the
paired-prose loss, which pulls the prose vector toward the script vector. It
matters only for cards that exist as prose alone, and Claude recommended
leaving it out unless I want `e` for hypothetical cards soon.
