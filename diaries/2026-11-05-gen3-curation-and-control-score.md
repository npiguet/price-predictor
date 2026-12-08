# November 5, 2026 — Gen-3 curation and control score

**TL;DR:** An overnight stretch of gen-3 effect-model work landed with no
prompts from me until 22:40. It covered corpus curation, new loss terms and
the control score that now picks checkpoints.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

The only thing I typed all day was `/context` at 22:40, so everything else I
know about this day comes from the commits, which run from just after midnight
to about 08:20. This was the long gen-3 task list (spec 025) being worked
through while I was not at the keyboard.

The first stretch was the corpus side. The directed-rule batch registered
sixteen more rules, which left 69 of the 75 listed rules registered and six
(104.2a, 500.11, 701.12d, 701.3b, 702.62d, 702.98a) waiting on a decision from
me. Checking the unedited game copy against the live game kept turning up
things the copy dropped: whether a card was discarded, how a permanent was
cast, completed dungeons, control-granted links. Each was fixed in Forge. After
that came per-rule budgets, condition balance, and global placement of games
into strata with halves, then build-corpus using all of it. The pilot3 build
exits 0, because every half meets the rule-test precision target. The
300-game minimum applies only at the freeze.

The training side changed more. Every count and amount became a negative
binomial loss with a learned dispersion per field. Each term is divided by its
constant-prediction loss, floored at 0.04. A rule mask, hard or soft, decides
which outputs an added copy trains. Validation and saving now run on averaged
weights.

The biggest change is that checkpoint selection no longer uses validation
loss. A frozen selection set, with a reporting half kept apart, feeds a
control score made of probes, edit grids, rule tests and explained deviance,
mixed across strata. Caching the control-score inputs on the host cut pilot3's
cache from 2.97 GB to 0.21 GB and a scoring pass from about 90 seconds to
about 27. That is 0.12 of a 300-step epoch's training. The evaluator scores
the reporting half through the same scorer.

The rest of the morning went to making the docs describe gen 3 as built. I
also removed the compiler deprecation warnings, and I fixed a forced-ability
check that had mistaken a Forest's mana record for a forced land.
