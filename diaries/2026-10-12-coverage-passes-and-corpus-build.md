# October 12, 2026 — Coverage passes and corpus build

**TL;DR:** Self-play finished, and I spent the day getting the coverage passes
through repeated validation stops, a dead-card bug and a random-seat fix. By
midnight stage 3 was done and the corpus build was running.

The morning check found the depleted run finished at 9,872 match rows, but
full-strength had been stopped by the driver's early validation: the share of
trigger records naming their card line was 94.8% against a 95% floor. The cause
was the initiative mechanic's Undercity triggers, which Forge builds itself and
which can never name a printed line. Bad luck in which set came up first. While
there, I asked whether the random seat gives us deathtouch examples, attacking
with it and attacking into it. Claude sampled 200 record files: the random seat
attacks into an untapped deathtoucher about a third more often than the AI,
and gets blocked by one about 50% more often, often with a big creature dying
to a small deathtoucher. I decided that's enough for the model to learn the
rule. The one caveat is that withholding deathtouch in the stage-5 sweep would
remove those examples.

The restart passed, and full-strength finished at 12:38. Then the coverage pass
for training cards stopped at 13:05 on a different check, repeated events inside
a record, at 3.1% against a 2% limit. Coverage decks lean toward cards that
draw or mill several cards at once, and each card is its own identical event.
That was the third stop, and I said so: these breaks were getting annoying. I
asked which checks actually warrant stopping collection, and told Claude to stop
only when we fail to collect what we need, not over a few erroneous records
that can be dropped at build time. It's fine to report them. The driver now
stops on only five of its twenty checks, those that mean the run isn't
collecting what it's for, and logs the rest as warnings.

One of those warnings pointed at a real gap. A two-mode spell cast through
Flashback has its chosen mode keyed in a way that doesn't join the converted
text, and build-corpus would crash on it. A scan found only one such record, on
Wreck and Rebuild. I first deferred the converter fix to gen-3, then asked for
build-corpus to drop records whose key doesn't join instead, with a hard stop
if many fail to join, since that would mean the cards were reconverted after
collection.

The bigger finding came when I asked how many rounds gen-1's coverage took.
It was about 24 rounds, but along the way Claude found a problem present in
gen-1 too. The converted tree holds 451 card types that never go in a deck:
planes, schemes, vanguards and similar. Coverage treated them as top-priority
cards with no records. Forge can't load a deck containing one, so 71% of decks
failed and only about 8% of matches ran. Worse, the retirement rule charged a
stalled round to every card in a round's decks, loaded or not, so ordinary
cards retired without ever being played. I asked for the fix. I also asked
whether coverage runs had a random seat, since some cards the Forge AI will
never play but a random seat might. They didn't, so I had Claude add the flags
to the coverage and variants commands and change the driver to use share 0.5 and
probability 0.5. I stopped the driver and restarted it.

The restarted pass ran about eight times faster, around 127 games a minute.
That looked suspicious to me, since the depleted run did 10 matches a minute.
Claude pointed out a unit difference, a depleted match being best-of-7 and a
coverage match one game, and then checked the games themselves. Median game time
was the same in both, about 3.9 seconds. Depleted's mean was pulled up by a tail
of very slow games between coherent sealed decks, where the AI casts nearly
twice as many spells. So the speed was legitimate. The random seat also casts
about 50 spells and abilities per game in coverage, against about 16 for the AI.

Coverage then turned up a runaway game. A Gigantoplasm copying another creature
had a free "{X}: base power and toughness X/X" ability, and the random seat
activated it about 2,190 times at X = 0. I wondered why the creature didn't die
as a 0/0. Claude guessed an X mismatch, but I pointed out that setting base
power and toughness doesn't remove an existing +2/+2 boost, so the creature
correctly stayed on the board as a 2/2. I still wanted these dumb plays in the
corpus, including the no-op of setting 0/0 when it's already 0/0. I asked
whether this could be fixed at build time. It can't: the ability key is decided
in the Java collector, and a Gigantoplasm copy's granted ability dead-ends
there. Fixing it would need a collector change plus a new coverage pass, for
a small slice of mostly coverage records, so I left it for gen-3, expecting
similar records from cards without that level of indirection.

The training pass ended at 19:03 after 13 rounds: 31,466 of 32,375 cards reached
50 records, 857 castable cards stayed short, 52 were judged uncastable. The
held-out pass followed, and I relaunched the driver at 19:54, which started a
second training pass for the stragglers. Its rounds were taking 35-40 minutes
instead of 4-6, with the decks now built from the hard leftover cards. I asked
whether the last games had degenerated into cases where no one can win, then
dropped the question and stopped the run, since we'd extracted as much as we
could. I asked Claude to rewrite the driver to skip everything already done.

That went wrong in two ways, both Claude's. Its first dry run broke a line
continuation in the copied script and started a real depleted run, which is why
processes "wouldn't die"; its 17 match rows were valid and it filed them into
depleted. It had also edited the driver while the original bash driver was
still alive, so the driver started variants early and then marked it done
when I interrupted. Claude removed the marker. The rewrite now writes a
done-file per step, and I created the two coverage ones by hand.

After restarting, I asked what comes after variants: stage 4, the corpus build,
then the stage-5 training sweep. I asked Claude to watch the driver and start
the build when it finished, and to compare the build command against gen-1's.
That check ran long, and I told Claude I only wanted the command-line arguments
compared, so that we don't repeat the restart that cost me the self-play run.
The only deliberate difference was holdout unit `template` instead of `text`.

I also asked what `scorer-smoke-test` was. It checks that the effect model's
embeddings can feed the sealed scorer, and since I'd already said I didn't care
about comparing with the sealed encoder, I dropped it from the sweep.

Late in the evening I asked for the first sweep arm to start automatically once
stage 4 succeeds, with gen-1's hyperparameters except for the agreed gen-2
changes. I wanted each arm to keep its logs, with the command line as the first
line, and all probe results next to the trained models, so nothing is lost.
Claude built a per-arm runner for that. For the withheld keyword I chose the
same one as gen-1, cascade. I also had the deferred gen-3 items written into a
provisional draft design record under `experiments/` with a placeholder date,
not into the gen-2 record, and allowed Claude to commit freely, except for
anything under `output/` or `models/`. Variants finished at 23:57 with about
1.45 million records, and the build started.
