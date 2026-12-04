# October 11, 2026 — Gen-2 collection deviations audit

**TL;DR:** The gen-2 stage-3 collection turned out to differ from gen-1 in
several quiet ways, so I threw out the first self-play data and restarted. I
then had Claude audit every remaining setting to avoid a third restart.

I started the day by asking how the collection was going. Both self-play runs
had finished overnight, but the coverage step had aborted. The driver's
10-minute early check fired while the coverage command was still counting the
existing 5 GB corpus, saw no new shards, and read that as a failure. The fix
was to start the clock at the first new shard.

While looking at that, Claude noticed that gen-2 had been collecting without
two settings gen-1 used: snapshot tier 4 (hands and graveyards) and the
damage-step probes. The gen-2 quickstart had simply left both flags out, and
the pilot used the same commands, so nothing caught it. Tier 4 can't be added
afterwards, and the coverage runs have to match the self-play depth, otherwise
the tier list becomes a marker of how a record was collected. Claude offered
three options, leaning toward keeping tiers 1-3 and adding probes. I went the
other way: I asked to get rid of the tiers option entirely, since I couldn't
think of a case where I wouldn't want to collect everything. Snapshots now
always carry all four tiers and probes default to the eight damage-step
keywords. I agreed to recollect both self-play runs, about 13,000 matches. The
old data was archived, not deleted. Claude did the change through an agent,
checked it with a six-minute smoke collection, and committed it.

After the restart, the thing I wanted to know was whether this was the last
surprise. I didn't want to throw away another 20 hours of collection. So I had
Claude compare gen-1's real commands against the driver, flag by flag, and then
compare the actual records from the two generations. This found two more
deviations. The gen-1 quickstart documents 2 interventions and 2 probes per
game, but the gen-1 session transcript showed I had really run 4 and 4 on the
depleted run and both coverage passes, with 2 and 2 only on full-strength. The
gen-1 records agreed. The variants round had also been set to 500 decks where
gen-1 used 4000. I asked what that difference means in practice. With 500 decks
there are roughly 11,500 slots for about 16,000 variant scripts, so around half
the variants never land in any deck and yield no records. Variants are the data
that teaches the model to read a script's numbers rather than recognize the
card, so losing half would have hurt. Both were fixed in the driver before
anything restarted. Everything else checked matched or was a deliberate gen-2
change: no what-ifs, the random seat, real attack and block decisions always
written, and one record per charm mode.

I restarted the collection at 14:13 and had Claude correct the gen-2 quickstart
so its stage-3 commands match what the driver actually runs. The point is that
the next generation should start from the real settings. The gen-1 quickstart
still lists 2/2 budgets, which is not what gen-1 ran, and I left that alone.

By the evening the depleted run was steady at about 10 matches a minute, 41%
done, with a projected finish near 06:45 the next morning. I had Claude push
both commits.
