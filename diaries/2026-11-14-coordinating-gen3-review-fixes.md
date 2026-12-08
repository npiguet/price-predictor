# November 14, 2026 — Coordinating the gen-3 review fixes

**TL;DR:** I spent two days letting a Fable coordinator run the gen-3 review
fixes through one Opus agent at a time. My own input was a handful of decisions
about which rules the directed forks should keep.

The work started on November 13 with Claude asking me decisions D1 to D8. I
accepted most as recommended. On D4 I said I did not understand the decision
and asked for the problem, causes, consequences and a suggestion. After the
explanation, Claude's recommendation was also where I would have gone anyway.
I also told Claude that any persistent change needs the spec files updated to
match, and that the on-disk layout should stay frozen for all of gen 3 unless
data collection turns up a coverage gap. Claude then ran implementers and
verifiers package by package. Later I told it to stick to one Opus agent at a
time after the current three finished. The 5-hour limits were annoying, and
each restart or pause of more than an hour makes me pay for the token cache
write again, so rushing with several agents at once bought nothing.

I was away for much of the 13th and asked for a summary of what had landed and
what remained, plus a results summary once everything is done. When the session
got too full on the morning of the 14th, I asked whether the handoff was good
enough. It was not, so Claude rewrote it with a "Resume here" section. I also
asked what happens to a running WP5 agent if I clear, and got a clean answer.

On the 14th my decisions were mostly about the directed-fork rule list. For
some rules that could not be seen on the wire, I said to write them into the
gen-3 experiment as known limits, with enough context for me in six months.
Claude had mentioned that rules arriving after the list was fixed wait when
more than five newcomers appear. I said I was not sure I understood what that
rule meant, or what we were waiting for, and it felt weird. Then I said to
register the 15 now and drop the cutoff. Claude registered five and gave
reasons for leaving ten off.

When Claude recommended removing three rules whose fork was spent but whose
pair stayed one-sided, I asked whether those are exactly what directed forks
are for. I decided to keep all three and have a read-only trace run. The trace
found that about a third of the 69 rules would yield a tagged record as
registered, and that about 16 variants write no record their detector can tag
at all. I asked for more information on the three follow-up questions. Then I
said to build steps 1 to 4, take the hopeless rules off the list, and refuse
game restarts, since some of them might still get records via the random seat.
