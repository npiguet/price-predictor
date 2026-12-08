# October 23, 2026 — Fork fixes, five-section records

**TL;DR:** I fixed how forced fork records match live ones, then reshaped the
experiment records into five sections. Three forge-connector reviews merged and
I settled two gen-3 decisions.

*Reconstructed from my prompts and the day's commits; the session transcripts
are gone.*

The morning went to making forced (interventional) records match what a live
game records. Before I started I told Claude that on-disk record formats can
change freely, because gen-3 will not reuse gen-2's records: any fix that makes
the new version more accurate goes in. I also said it could run the install
build whenever it needed, and that I had started no worker JVM myself, so any it
found were Claude's or a subagent's and could be killed. The commits that
followed fixed the fork reading its state before the forced ability reached the
stack, mid-resolution casts, and events being filed under the wrong item. Later
I asked for the extra worktrees to be removed.

At 13:24 I cleared the session and started the first of three runs of the same
forge-connector review request: fresh eyes, three subagents with separate
concerns, then adversarial subagents on the findings. I repeated it twice more
over the day, and each one ended with me asking to merge into master. The last
time I also asked to push master.

The bulk of my attention went to the experiment records. I asked for a new
structure: TL;DR, Background, Description of the experiment, Result and Future
plans, each section ordered so an impatient reader gets most of it early. The
TL;DR should take thirty seconds to read. I then said the section names need not
be fixed, as long as the structure holds, and had both gen-2 documents
rewritten. I asked whether Claude had copied gen-1 text into gen-2, then how
much the gen-1 problem description overlapped with gen-1's conclusions. Once I
had the answer I said the overlap was fine and the new structure read much more
logically. Later in the afternoon I had the gen-3 record rewritten the same way.

Reading the gen-2 report, I kept running into unclear charts. The lethal-hits
chart showed percentages and absolute numbers with no hint of what the absolute
numbers counted, and I could not tell whether it showed training data or the
model's predictions. I decided chart titles describe the data and never carry
the conclusion, and that they must say whether it is data or prediction, since
many readers skip the text. That rule went into the skill. I also wanted the
noisy loss curves as solid lines, in different colours at the same thickness.

Going through the probes report, I disagreed with a few of its readings. The
encoder was trained against the board so that the board's information would be
in `e` if needed. "Draw a card" does not depend on the board and "destroy all
creatures with toughness 2 or lower" does, so a low outcome spread was not
evidence against the design. I also did not understand what units or what
"spread" meant there. For the trunk ignoring the `e` of other abilities on the
board, I argued that is the expected result, since restrictions mostly live in
the card vector. Only Shroud, Hexproof, Ward, Flying or "no abilities" corner
cases would care. And gen-2 never gave statics a vector at all, so that is a
bug, not a design. The record now says so.

That led to a gen-3 decision. Horsemanship worked much better than flying in the
evasion grid, and I wondered if they shared a Forge API type. I then asked
whether we had decided that gen-3 keywords and statics get their own `e`. My
answer was that a keyword gets its own `e`, and loses its flag on the card
vector, only if a Forge script fragment can be tied to it. A keyword the engine
implements fully in code has nothing interesting to put in `e`. The fragment
need not be on the card, as long as it is hardcoded somewhere in Forge and can
be copied in. The commit records the decision, with flags kept where other text
names the keyword.

I also raised a gen-3 idea on the data side: one random seat in every game,
acting at random for about half its decisions, to widen the variety across the
many rules to cover. Gen-2 found the random seat does not lengthen games. I
asked for arguments against, and then had it added as an option under
consideration. It is to be decided by per-rule detector counts. Separately I
asked whether marked damage or remaining toughness appears in the card slot,
since it matters for first strike, double strike and damage spells cast during
or after combat, and whether the caveats I had spotted were already filed as
gen-3 defects.

The evening was questions about the model. I asked for the parameter count of
the 256 model, whether sequence length enters it, and how the tokens of a
sequence reach the transformer's first layer, which I admitted I never quite
got. After freeing the GPU, I asked for a forward-only timing estimate for an
encoder pass and a trunk pass at the median sequence length. The day ended with
me asking Claude what my CPU, motherboard and power supply are.
