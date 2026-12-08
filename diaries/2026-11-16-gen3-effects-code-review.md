# November 16, 2026 — Gen-3 effects code review

**TL;DR:** I had Claude run a read-only review of the effects module,
forge-connector and my Forge changes for gen-3 bugs, in 19 slices with
a verifier after each group. By evening 15 slices and 4 verifiers were
back, and I asked for a handoff note so I could clear the session.

The review started from my instruction to slice the work across agents
so each one had enough context, and to report back before launching
anything. Claude proposed 19 slices cut along the data flow, so that
each reviewer holds both ends of one contract, for example the Java
snapshot writer and the Python reader. It also proposed verifier agents
that try to refute each claim. I accepted 19 slices because I had free
Fable resets available. I said that nothing is collected or trained yet,
so the order was Claude's call, and I wanted the verifiers on Fable too.
I kept the rule of one Fable agent at a time, because the five-hour
limit is low.

While the first reviewer ran, Claude noticed that the 13 tracked files
under `docs/gen3-review-2026-11-13/` had vanished from the working tree
and asked whether I had removed them. I had, without knowing they were
tracked. I told Claude it could commit the deletion. I also had it delete
the 025 progress memory, the agent brief memory and their scripts, and
clean up the references. That folder was never meant to be committed,
and I had not noticed another agent committing it. I said to leave the
history as it was. Later I asked for the branch to be fast-forwarded into
master, and for a worktree that was no longer useful to be removed.

The findings that came back were mostly about what the data says rather
than the wire format. The Java and Python sides agree on shape, but
a resolution is cut before Forge's post-resolution static check. So
356 live Equip effect halves record `attached` and never the stat
change. A fizzled spell's own entity already shows zero targets, and the
model reads that count. A Clone's copied lines are all written as
granted. Verifier 1 confirmed 11 of 17 claims, 5 partly, and refuted
1 as a defect, because the check does what the CLI contract specifies.

Later slices found problems of other kinds. A random seat's counterspell
aimed at an instant or sorcery counters nothing, in 37 of 37 live cases.
Sidecar keys held by several lines read only the first one, which breaks
text for saga chapters after I and for spells with an additional-cost
line. Variant lines are read through the prose vocabulary, giving 19.1%
unknown tokens against 0.12% for prose. On the Python side, the signed
field decoder under-reads uncertain changes: `[0,0,2,2]` decodes to 0.5.
Curation's survey keeps about 917 bytes per kept record in the parent
process, around 17 GB at 20 million records. Directed forks were
mechanically sound but badly balanced: 670 of 682 kept forks in the pilot
came from a handful of rules. Verifier 3 confirmed 18 of 20 claims with
none refuted. Verifier 4 confirmed 13 of 20, with 5 partly and 2 refuted.

I asked at one point up to what context size a handoff to a new session is
usually recommended. Claude said there is no documented number, and that
cost per turn and attention to early details are what set a practical
limit. It suggested handing off after the collection slices. I then said
I would be away for ten hours, and Claude kept working through the
slices alone. The usage limit cut in three times and each time the same
reviewer was resumed after the reset. With about 600k tokens in the
session I decided it had gone on too long. I accepted the cost of sending
one more message into that context and asked Claude to prepare a handoff
document, which it put in a folder outside the temp directory so it
survives the clear.
