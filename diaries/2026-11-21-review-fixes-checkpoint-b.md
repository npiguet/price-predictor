# November 21, 2026 — Review fixes reach checkpoint B

**TL;DR:** I spent the day steering the gen-3 review-fix plan through
checkpoint B, mostly by answering Claude's scope questions. I capped the review
so it could not snowball and deferred the heavy engine fix.

I ran the work through a coordinator session that dispatched subagents, and I
handed it over to a fresh session three times because the context kept filling
(one session was at 80%). Most of my own input was short decisions on questions
Claude put to me, so the day was about where to draw lines.

The first line was about scope. Checkpoint B starts with a review of the phases
that had never been reviewed, and I was worried it would snowball: the review
makes tasks, those tasks need review, and that makes more tasks. I pointed out
the plan had been in execution for three days. Claude offered two rules: narrow
what reviewers report to defects our own commits caused, and give review-born
tasks no review of their own. I wanted to keep the full set of checks from the
first rule, but I accepted the second, so the chain is at most one level deep.

The second line was what to defer. I said to go with Claude's recommendation on
the seven deferred tasks, so six of them come after the checkpoint and one is
closed as a documented limit. Later I did the same for ER2, a bug that only
shows when the permanent chosen for a sacrifice is also needed to pay mana.
Fixing it properly is engine work inside Forge's AI, with a real chance of
moving seed-pinned tests, so I deferred it. I also agreed to put five small
fixes, ones that change what a collection writes, right after the schema is
fixed and before the first real round, because the corpora are append-only and
a round collected earlier would keep those wrong records for good. I added KR6
to that list as well.

The third line was record schema. Six event parameters had been declared since
gen 1 and no writer ever filled them. Claude recommended dropping all six. I
looked at them and said the first three looked relatively important and the
other three not so much, so the schema now gets written values for
`spell_cast.from_zone`, `spell_cast.without_paying` and `damage_dealt.excess`,
and drops the other three. Late in the day, for B51, I picked option (b), which
writes `mana_by_color` on `mana_lost`. That changes what a collection writes,
so the third pilot gets collected again as a fourth.

Checkpoint B's own steps moved too. The Python unit suite passed alone (7,266
tests), and the connector and Forge suites were green. Two integration files
failed only because the converted tree predated a change and every collection
now refuses it. I said yes to deleting that tree and the old Stage 0 inputs.
The second pilot then played 560 games and produced 112,575 records with no
crash. The B48 fix showed in it: copies with a wrongly keyed granted keyword
went from 103 to 0.

On the day before, I had asked to be asked the three open questions with more
detail. On the one about keeping spec-required capabilities that no directed
rule uses, I asked a different question first: why was it planned, and why is it
unused, since it was probably built to be used. I wanted that answered before
deciding. I also asked for a percentage estimate of the plan. By task count it
was 61% done, and Claude put the effort figure nearer 55%.
