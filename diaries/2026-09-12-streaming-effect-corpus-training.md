# September 12, 2026 — Streaming the effect corpus

**TL;DR:** My first real `train-effect-model` run printed nothing and ate 12 GB
of RAM before I killed it. Claude traced it to one line loading the whole
corpus, and we rewrote the trainer to stream it one shard at a time.

I launched the run with `--withhold-keyword cascade` and saw no console output
at all, only the process's memory creeping up until I killed it. The Ctrl-C
traceback landed inside the corpus loader, which turned out to be the whole
story: the loader built a list of every record before anything could be
logged, so the silence and the memory growth were the same defect. Claude
measured the corpus at roughly 14.2 million records across 701 shards, about
50,900 games. Holding it all in memory would take hundreds of gigabytes on a
machine with 32 GB. It was also the only place in the effects package that
materialized the stream, even though the plan already claimed the corpus was
never fully materialized.

Claude first told me parsing ran at only 409 records per second, which meant
nearly ten hours just to read the corpus. I was a little surprised, since that
seemed one or two orders of magnitude too slow. I pushed back and the number
was wrong: it came from a measurement taken with memory tracing switched on.
The clean rate is about 4,000 records per second, so a full pass is about an
hour and one shard parses in about five seconds. That killed the worry that
parsing would dominate and made shard prefetching not worth building. The
memory figure got re-measured by real process size too, and came out worse
than first stated, at around 45 KB per record, or 663 GB for everything.

The design Claude proposed came with four decisions I couldn't follow as
written, so I asked for them again in the plain-language style the
feature-workflow skill demands. The rewrite worked. In the second pass I
suggested reserving a few whole shards purely for validation instead of
freezing some arbitrary number of validation records. Claude agreed it was
cleaner: it removed the need to hash game ids into a held-back group, and each
reserved shard splits itself into the card-disjoint and game-disjoint sets. I
also had assumed games never straddle shards, and Claude confirmed that
empirically, because each shard carries its own game-id namespace.

The final design reads 18 training shards per epoch, so a 40-epoch run covers
all 701 once, with 4 reserved validation shards that are never trained on and
a capped sample of 2,048 records per set cached for the whole run. I told
Claude to update the specs so they reflect what was implemented, and they were
amended along with the package notes.

Once memory was fixed, the smoke run hit a second, older bug. Records for
token creatures carry a provenance key pointing at a converted script that
doesn't exist, because the collector files tokens under the card tree while
the converter writes them to the token tree. All 62 affected paths were
`*_token.txt`, about 0.07% of records, rare enough to miss in a two-shard run
and certain to hit in a real one. The sidecar lookup now raises a dedicated
exception that is tallied and logged each epoch, while an unconfigured tree
still fails loudly. A two-epoch run over 16 shards of my real corpus peaked at
5.99 GB, with training loss falling from 36.0 to 30.3 and card-disjoint loss
from 17.6 to 14.3.

I had Claude commit it on a branch. Afterwards I asked whether the experiments
file needed updating too. Claude's answer was that mostly it did not, but one
sentence still named the function it had deleted. It also pointed out that the
design doc predicted 95% of games discarded at an 8% holdout while the real
corpus lost about 78%. The fail-fast check for an empty card-disjoint stratum
was never implemented, so nothing was regressed there. The experiments file
had an uncommitted edit from outside the session, so Claude left it alone and
asked whether to touch it. I exited without answering.
