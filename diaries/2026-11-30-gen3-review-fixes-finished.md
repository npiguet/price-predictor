# November 30, 2026 — Gen-3 review fixes finished

**TL;DR:** One long coordinator session, running from Nov 26 to Nov 29, took
the gen-3 review plan from 433 done and 78 open to every task ticked. It
ended with three pilot collections, a merge to master and a Forge push.

I ran this as one long Opus session that coordinated subagents, so most of my
messages were short answers to questions Claude put to me one at a time. The
transcript spans several days, so this entry covers all of it.

By Nov 26 the plan was mostly a code-health grind. Claude dispatched agents
for the refactors and checked each one itself in a worktree, comparing
characterization output before and after. The pace bothered me, so I asked
whether tests were the cause. Claude measured it from the agents'
transcripts: about 40 to 45 percent of agent time went to running tests or
waiting for them, against about 25 percent doing the work. The whole
`tests/unit/effects` run took 12 to 15 minutes each time. I asked whether the
full suite was needed for each task, and the answer was no. We switched to
running only the tests a task's diff could affect, with the full suite at
phase ends. Later I told Claude to drop a "baseline" run it had put in a
brief, since we had already agreed baselines were wasted time without
something specific to measure. Pytest-xdist then cut the whole `tests/unit`
from about 17 minutes to about 6.5 on six workers.

Several decisions came up as plain-text questions. For J08, the idea I had
on Nov 17 of measuring how far a keyword moves the prediction, not just which
way, I chose to take each move's right size from the record's own events. The
score is the share of the right move per combat. In gen-3 it is only a report
line, and feeding it into the control score goes to the gen-4 record. For
GR5, keeping the mana-spent columns would bring back a tell: zero mana spent
shows on 73 percent of forced resolutions but 0.7 percent of live ones. I
asked whether separate cost and effect halves already solved it. Claude said
the tell sits in the effect half's own input. I chose to keep the zeroing and
write the limit down, with the fix in gen-4. Since no training runs exist yet
and gen-2 numbers are not comparable anyway, I said to fix things like
`relation_values` and the M22 reconversion now, or park them in the gen-4
record. I also said the task list is temporary, so anything it holds that
matters must live in the gen-4 section of known gen-3 problems.

The checkpoint run on the 2026-11-23 pilot found a real bug. Three training
runs did not end with identical weights, and Claude traced it to a memo keyed
by an ability's text alone. One text like "draw a card." belongs to many
cards with different scripts, so the script-API head learned from whichever
line it met first. For ER2, a cost-payment quirk, I was surprised that Forge
would get something so mechanical wrong and asked if the bug was in our
record code. Claude confirmed it was Forge's AI deciding and casting. I
chose to leave Forge's logic alone and record it as a known limit.

On Nov 28 I said to ignore the paused collection, finish everything, merge
the Forge branch and reconvert. When Claude wanted to tag record directories
with a Forge commit, I said a commit is too specific and a version number is
more flexible. Claude built that as a collection version, and my paused
36-hour round was refused by it, which I said I would probably delete. The
pilots found saga chapter keys, a trigger with no legal target and a
duplicate-check artefact. The third pilot ran 12.6 hours because I forgot to
stop it overnight. It was clean apart from one cut game with two Faceless
Butchers looping, so the duplicate check now judges a game only once its end
marker arrives. For G10b I said to take the full subtype and keyword lists
from Forge's source, giving 565 subtypes and 203 keywords.

I also asked for a CodeScene look at `scripts/`, then widened it to a review
by the `/review` criteria since I plan to reuse the probe scripts in gen-3.
It found 65 findings, with 22 decisions I parked in a questions file.

Master was fast-forwarded and pushed on Nov 26, 27, 28 and 29, and the
`effect-record-hooks` branch went to my Forge fork.
