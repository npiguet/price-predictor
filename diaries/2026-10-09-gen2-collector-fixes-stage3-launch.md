# October 9, 2026 — Gen-2 collector fixes, stage 3 launch

**TL;DR:** I fixed the collector and probe bugs from stage 0, ran two short
pilots that turned up seven more defects, and launched the long stage-3
collection. A memory reaper then broke the driver, and I restarted it.

I started the day by telling Claude that the three open problems were bug
fixes and didn't need the full speckit cycle. The collectors had been dropping
deaths caused by state-based actions: none of 565 lethal-looking damage events
carried the death. Claude's Opus agent fixed that, and I then asked whether the
two limits it reported could be fixed too. They could, with a wider rule: any
permanent leaving the battlefield during the state-based check right after a
resolution belongs to that resolution. The pilot went from 0 of 556 deaths
attached to 23 of 23. The two probe fixes (legality read from the gate, and an
untrained verdict head flagged as unavailable) went in as well. When I asked
whether the agent had found other gaps like this, the answer was "not
systematically", and I decided to leave the dropped-event audit and the other
leftovers for gen-3. Claude saved them to memory.

Stage 1 then ran. The reconversion exposed one more converter bug: the faces of
the 19 Alchemy specialize cards were numbered in an order that changed from
run to run, so gen-1 data for them could have been matched to the wrong
text. I noticed set codes in the vocabulary and had Claude remove them from the
effects vocabularies only, leaving the price model's seeding alone. That took
`vocab-script.txt` from 4,943 to 4,429 tokens. I also questioned the SV49
label, which turned out to be Rite of Ruin spelling out all six sacrifice
orderings as separate chains. That's real, and I left it.

Because JSON parsing had been a bottleneck several times, I asked about other
formats. Claude benchmarked and recommended keeping JSON, since the real costs
were object construction and GIL contention. I asked for two things in
parallel with the first pilot: sharing provenance-key objects (about 25% faster
record building) and moving batch preparation into worker processes. The
workers lifted training from about 3.8 to 5.3 steps per second.

The first pilot (133 matches) led me to ask about the what-if legality
records. After talking through why we had kept them, I decided to stop
collecting them. I doubt the number of examples is why legality isn't
mastered; I suspect corpus sampling and architecture. I also raised the random
seat so the two probabilities multiply to 1/8, as 0.25 times 0.5.

I then asked for a second, fresh run with every downstream command exercised,
and told Claude to stop only when it was done. It ran 30 minutes and produced
812,800 records. About 1,750 AI blocks faced a truly random attack, against
roughly 90 in the first pilot. The smoke test found real defects: charm lines
with several triggers were keyed under only the first, the decodability check
scored nan because of a letter-case mismatch, and pumps with no duration were
recorded as `instant` although Forge ends them at end of turn. I agreed that
the duration problem was exactly what I had hoped this run would catch. For the
Bristly Bill game that reached +2,098,760 power, I picked a hard cap at 40 on
magnitude targets over my own suggestion of decay, since amounts that large
come from game state, not from the ability's text. I also had Claude make
legality families the rarest single restriction on the board, and I dropped
the sealed-encoder comparison because I didn't care about it.

I merged the work to master, pushed, deleted the feature branch and left stage
3 to Claude. The reaper stopped the driver for low memory at 17:49. The
collection kept running but could no longer start processes, so it slowed from
about 14 matches a minute to 4. Its original driver turned out to still be
alive, and for a minute two drivers ran at once. Claude added a lock file,
append-only filing and cumulative targets, and the run resumed from 1,863 rows
at full speed.

Late in the evening I questioned the full-strength run and the held-out
abilities. The full-strength run is where held-out cards appear in ordinary
sealed decks, since the depleted run excludes them by design. Claude's coverage
curve showed the 8,403-row target overshoots gen-1's game volume, because
random-seat matches write no rows, and proposed 6,300 rows or 3,150. I also
worried that holding out a script family leaves nothing to teach that rule. It
doesn't: only the combination is held out, and just 7 of 759 held-out texts
contain a part nothing else teaches. I hadn't picked a target by the end of the
day.
