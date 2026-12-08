# November 22, 2026 — Gen-3 review fixes overnight

**TL;DR:** I froze the gen-3 record schema, then left the coordinator
running while I was away. By afternoon the collection was ready to launch.

The evening started with the fourth pilot, which Claude ran at 6 workers
after a fix for drained mana and one for colourless mana. Colourless mana
had been counted under no colour in three places: floating pools, cost
halves and what a permanent was paid with. After the fix it showed on 172
of 1,808 cost halves, where the third pilot had none. Claude then had a
subagent cut the test fixture from that pilot.

The one real discussion was about the directed-fork list, the rules the
collector forces because ordinary play rarely shows one side of them.
Claude proposed re-deriving it from the pilot's counts. I asked why we were
compiling the list before the coverage run, since we cannot know what is
rare until then. Claude agreed and explained the list was a starting
estimate that the round corrects as it goes. A 500-game pilot that was
itself directed is the wrong source, and it inflated 118.12b with its own
forks. So the list stays as committed, and re-deciding it moved into the
quickstart, after the first full round, because I doubted the round would
finish before the plan did.

I also caught an ordering error. Claude had fixed the record schema right
after the deferred collector tasks were listed, but those tasks were
deferred precisely because they change what a collection writes. I had
expected the schema to be fixed after them, and Claude reverted the order.
Then I said I would be away for about ten hours and told it to keep going,
skipping anything that needed my decision.

It finished the six deferred tasks, froze the schema, and worked through
Phase F, the code-health block and checkpoint C. Most of the reader-side
work in Phase G followed. When I came back, I answered its open questions
one at a time. On fork copies counting toward a rule's training share, I
chose to keep counting them, as long as examples are picked at random among
all shards. I set the target at 100,000 games, about 12 GB. The 8 GB figure
had only been an order-of-magnitude guideline. I closed the Forge AI
double-tap question after Claude admitted its premise rested on our own
random seat, not on anything seen in a real game. I said I was confident
the Forge AI would not make that illegal play and no test was needed.

Claude also found leftovers from the earlier session: a scratch
`build-corpus` that had run for five hours, and six orphaned workers. They
had been stalling an agent's test runs, and it killed them.

I said we would run out of weekly usage some time that day. That would
interrupt the code work but leave the main gen-3 collection undisturbed, so
I asked for the quickstart to be correct for that purpose. Claude found that
the two variant rounds would have been refused, because they shared a flag
that only one collector accepts. It also produced the missing probabilities
and any-target card-list inputs.

Late in the afternoon I had Claude fast-forward master and push it, then
update the handoff and give me a resume prompt for a fresh session.
