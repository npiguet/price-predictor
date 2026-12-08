# October 21, 2026 — Effect module review day

**TL;DR:** I spent the day having fresh review sessions tear through the
effect module and the Forge hooks, with every fix that could touch results
logged in the experiment records. Run B256 also got folded in, and the low
"affected" doubt on activated pings was traced to their wording.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

The day started with a quick question about how run B256 was doing and a
request to run the probes on its best epoch too. By evening it was folded into
the gen-2 record. B256 never got below run A256's epoch 53, so A256 keeps it,
and B256's own lowest epoch (55) and its last one were probed. With three
widths side by side the picture is mixed: the 64-wide line has the lowest loss
on unseen texts, the 256-wide line the lowest on known texts and the best
probes from the continuation runs on, and the 128-wide line the weakest probes
at every stage.

Most of the day was review. I started a /review of the effect-model module,
and a separate one of our commits on top of Forge's main branch. For the
Forge side I asked Claude to double-check that copied code was copied for a
good reason (private methods, things not reachable otherwise). I also repeated
a rule I had already given in an earlier session: a rebased patch series is not
how I want to manage that branch. A regular branch is fine, and merge conflicts
with upstream are acceptable because I don't plan to merge back. That led to
fixing the CLAUDE.md line and the build instructions (install, not package).

I kept restarting the review in new sessions because I wanted fresh eyes. When
one session turned out to remember past reviews, I pointed out that this
defeats the purpose of starting over, and told it to use the /review command
with its guidelines. The standing instruction for all of them was the same:
changes that alter gen-2 behavior are fine, because gen-3 needs a full data
collection from scratch anyway, so backward compatibility of file formats does
not matter. But any bug that could visibly affect the model's predictions or
probes had to be written up in the gen-2 experiments file as a problem, with
how it may have affected the results, and in the gen-3 file as an improvement.
Everything else is noise I don't need in those files. Because several agents
were touching the effects module at once, I also asked Claude to find which one
was working there and message it, and later to clean up its worktrees and check
for stray pytest processes before merging back.

One correction of my own came out of that: I didn't think triggers can resolve
without going through the stack. Replacement effects can, but triggers can't,
and the full comprehensive rules are in the rules folder to check.

The Forge review turned up real label problems. Block-legality labels were
taken from the AI's unfinished block plan. Library reveals reached no entity,
prevented damage had no recipient, and outcome notes marked the acting card as
affected. Later in the day, four more: a double striker's regular-step damage
assignment was dropped, post-damage events leaked into the combat record, the
AI's mana-planning queries were written as tap-for-mana trigger records, and
prevention notes of 0 appeared. These were measured on the 316 full-strength
raw shards and recorded against gen-2, with the gen-3 fixes noted. One
consequence is that the combat grid's edits kept the base record's assignment,
so its first-strike and power-axis readings may be understated. Another
playability finding: gen-1 and gen-2 AI-seat verdicts were policy, not rules,
and gen-3 computes them from the rules alone. A withheld keyword had also been
deleted rather than expanded, so gen-2's zero-shot slice measured a missing
ability instead of a keyword read through its definition. By night the
experiments record listed fifteen more defects in the corpus build, targets,
evaluator and probes that shaped gen-2.

In the evening I asked to investigate the low P(affected) on activated pings,
then had that investigation added to the gen-2 conclusions and as a gen-3
point. The doubt turned out to be about wording. Replacing "any target" with
"target creature" lifts the gate above nine in ten on every checkpoint, while
the phase and the tapped source barely move it. Training holds only about 70
resolved tapping "any target" damage abilities, so it is a rare wording that
field weighting can't see.

Last, I had a session review the gen-2 and probes design documents with one
subagent per axis: visualizations, style guide, structure, and missing
charts. I pushed back on two of the suggestions. I don't care about the
unreported build-corpus metrics, since we already decided to revamp that for
gen-3 and I'm more interested in probing for game-relevant knowledge. And I
rejected replacing the 17-panel toughness sweep with crossing-point dot plots:
those panels convey the meaning well, and I had disliked the earlier dot plot
as unclear. The rule I gave was not to collect more data, but to build new
charts from what already exists.
