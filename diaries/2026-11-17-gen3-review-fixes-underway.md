# November 17, 2026 — Gen-3 review fixes underway

**TL;DR:** I turned the gen-3 review's findings into a checkbox execution
plan, answered its open decisions, and had coordinator sessions work through
Phase A. Along the way I tracked down two tests that each loaded a 602 MB
dump, and decided to drop gen-1 and gen-2 reading altogether.

Early in the morning I asked for a plan that other agents could follow over
many sessions, with a coordinator ticking boxes and Opus-or-cheaper
subagents doing the work. I added two constraints before the plan was
finalised: every file we own that gets touched must end at 10.0 on
CodeScene, and tasks must be sized so an agent stays under roughly 300k of
context, 500k at most. Forge's own classes are excluded, because only what
we own is subject to the rule. I also had the CodeScene skill branch merged
into master, and that session turned out to be what kept the leftover
worktree folder locked, since its processes were started inside it.

Then I worked through the review's open questions. Several of Claude's
suggestions I said I did not understand, so it re-explained them. On the
fizzled-spell question I said the model should see the target count as cast,
because "the target was removed before this spell resolution started" has no
other way to be expressed. On library peeks I said the drawn or looked-at
cards are part of the outcome and fine to show, and that a numeric head for
"how many cards from the top we know" might be worth training. For damage
assignment I chose not to show the model the choice, because that is the
only way it could learn the deathtouch-plus-trample outcome, and the
assignment is mostly mechanical anyway. On validation I argued that its
strata should mirror the training strata, otherwise we do not score what we
train for. I also said I would rather rule examples sit in the training set
than the validation set, and I might add magnitude probes like the combat and
damage ones.

Around 11:00 a full unit run had been killed for lack of memory, and I told
Claude that nothing heavy was running and that it had apparently written huge
tests that could not run. It measured instead of guessing. The new tests were
fine at about 660 MB each. The culprits were two older tests, one for the
sealed vocabulary build and one for `serve`, that each parsed the real
AllPrintings dump and cost about 5 GB. They now point at missing files. The
kill itself was mostly coordination: two subagents had each started a full
suite at once, so the plan now allows only one long suite at a time. Claude's
own measuring script also spawned a cascade to 44 GB because it lacked a
main guard.

In the afternoon Claude asked about D19, what the reader does when two lines
of one face declare the same sidecar key. I chose to refuse everywhere. I
said only the current format matters, and that code for older formats lives
in git history if it is ever needed. That rule led directly to the evening's
bigger call. I asked why we had gen-1 and gen-2 fixtures at all, and said I
thought we could drop those tests and the ability to read them. Claude found
the cost was large, roughly 220 references across 36 source files and 119
test files. It still agreed, because gen-3 needed none of it. I said yes, and
it became a task ahead of the code-health blocks, so no effort goes into
bringing those branches to 10.0 just before deleting them.

On the Chandra case, Claude checked that `NICKNAME` is already converted to
`CARDNAME` across the corpus. Only 32 lines type a short name out by hand,
and most of those are not self-references, so no mechanical rule separates
them. Fixing the few real ones in the Forge scripts is the cleaner route, and
Claude offered that as a small task.

Three times during the day a session reached 300k to 400k of context, and
each time I had Claude write a handoff so I could /clear and resume. The last
one left two agents running: the gen-1/gen-2 removal and the last Phase A
converter task.
